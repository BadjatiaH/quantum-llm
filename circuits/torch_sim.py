"""Minimal batched statevector simulator in plain PyTorch.

It runs the *same* ``ops_fn`` circuit definitions as the PennyLane path: the
gates are recorded with PennyLane's queuing (no device involved) and applied as
batched matrices to a ``[N, 2^n]`` state. Everything stays a torch op, so it is
differentiable with backprop and runs on the GPU.

Fast path (used whenever the circuit allows it). The circuit is recorded twice
with random sentinel parameter values, which tells for every gate where its
angles come from (an input, a weight, or a constant). That plan is then fused:

  - all single-qubit gates on a wire between two-qubit gates become one 2x2
    matrix, built directly in torch; wires with the same gate pattern are built
    together (one batched call per gate position, not one per wire);
  - the first single-qubit gates act on |0...0>, so the state starts as a
    product state built from outer products instead of gate applications;
  - runs of constant two-qubit gates that only permute basis states and/or
    multiply them by phases (CZ, CNOT, SWAP, ...) become one gather + multiply
    over the whole state, e.g. a full CZ ring is a single elementwise product;
  - all <Z_i> are read with one matrix product.

For the library circuits (8 qubits, 2 layers, CPU) this is 3-8x faster than the
generic path and 6-18x faster than PennyLane's default.qubit; on a GPU the cut in
the number of kernel launches matters even more at small batches.

Gates the fast path has no formula for (two-qubit rotations, U2, ...) are applied
with their PennyLane matrix inside a plan. Circuits it cannot plan at all, because
a gate angle is computed from the parameters (e.g. ``2 * x``), fall back to the
exact generic path below, which re-records every call. The plan assumes the gate
sequence does not depend on the parameter *values* (true of any circuit you can
differentiate). Both paths are checked against PennyLane (states, outputs and
gradients) in tests/test_models.py.
"""
import pennylane as qml
import torch
from pennylane.ops.functions import bind_new_parameters

_CONST_CACHE = {}


# ---------------------------------------------------------------------------
# Generic path: record every call, apply every gate's matrix
# ---------------------------------------------------------------------------
def _flatten_ops(ops):
    """Decompose until every op is a 1- or 2-qubit gate with a matrix."""
    out = []
    for op in ops:
        if op.has_matrix and len(op.wires) <= 2:
            out.append(op)
        else:
            out.extend(_flatten_ops(op.decomposition()))
    return out


def record(ops_fn, inputs, weights):
    with qml.queuing.AnnotatedQueue() as q:
        ops_fn(inputs, **weights)
    return _flatten_ops(qml.tape.QuantumScript.from_queue(q).operations)


def _matrix(op, device, dtype):
    if op.num_params == 0:  # constant gates (H, CZ, CNOT): build once per device
        key = (op.name, len(op.wires), repr(op.hyperparameters.get("control_values")), device, dtype)
        if key not in _CONST_CACHE:
            _CONST_CACHE[key] = torch.as_tensor(op.matrix(), device=device).to(dtype)
        return _CONST_CACHE[key]
    return torch.as_tensor(op.matrix(), device=device).to(dtype)


def _dtypes(inputs):
    real = torch.float64 if inputs.dtype == torch.float64 else torch.float32
    return real, (torch.complex128 if real == torch.float64 else torch.complex64)


def simulate_state(ops_fn, n_qubits, inputs, weights):
    """Generic path. Returns the state as a tensor [N, 2, ..., 2] (n_qubits trailing axes)."""
    if inputs.dim() == 1:
        inputs = inputs.unsqueeze(0)
    N, n = inputs.shape[0], n_qubits
    real, cdtype = _dtypes(inputs)
    inputs = inputs.to(real)
    weights = {k: w.to(device=inputs.device, dtype=real) for k, w in weights.items()}

    psi = torch.zeros(N, 2 ** n, dtype=cdtype, device=inputs.device)
    psi[:, 0] = 1
    psi = psi.reshape(N, *[2] * n)
    for op in record(ops_fn, inputs, weights):
        psi = _apply_matrix(psi, _matrix(op, inputs.device, cdtype), op.wires, n)
    return psi


def _apply_matrix(psi, U, wires, n):
    """psi [N, 2, ..., 2]; U [d, d] or [N, d, d] acting on ``wires`` (in that order)."""
    N, k = psi.shape[0], len(wires)
    src = [1 + w for w in wires]
    dst = list(range(n + 1 - k, n + 1))
    p = torch.movedim(psi, src, dst).reshape(N, -1, 2 ** k)
    p = p @ U.transpose(-1, -2)  # works for [d, d] and broadcast [N, d, d]
    return torch.movedim(p.reshape(N, *[2] * n), dst, src)


def expval_z(psi, n_qubits):
    """<Z_i> for each qubit: [N, n_qubits] (psi [N, 2, ..., 2] or [N, 2^n])."""
    prob = (psi.real ** 2 + psi.imag ** 2).reshape(psi.shape[0], -1)
    if n_qubits <= 16:  # one matrix product against the [2^n, n] table of Z eigenvalues
        return prob @ _z_signs(n_qubits, prob.device, prob.dtype)
    N = prob.shape[0]   # wider: the table would be large, so take each qubit's marginal
    marg = [prob.view(N, 2 ** i, 2, -1).sum((1, 3)) for i in range(n_qubits)]
    return torch.stack([m[:, 0] - m[:, 1] for m in marg], dim=1)


def _z_signs(n, device, dtype):
    """[2^n, n] matrix of Z eigenvalues: +1 where qubit i is 0 (wire 0 = most significant bit)."""
    key = ("zsigns", n, device, dtype)
    if key not in _CONST_CACHE:
        idx = torch.arange(2 ** n)
        bits = (idx.unsqueeze(1) >> torch.arange(n - 1, -1, -1)) & 1
        _CONST_CACHE[key] = (1 - 2 * bits).to(device=device, dtype=dtype)
    return _CONST_CACHE[key]


# ---------------------------------------------------------------------------
# Fast path: plan once, fuse, apply
# ---------------------------------------------------------------------------
def _gate_2x2(name, p):
    """Matrix of a parametrised single-qubit gate (PennyLane conventions) from real
    angle tensors ``p`` of shape [] or [N]; returns [2, 2] or [N, 2, 2] complex."""
    p = torch.broadcast_tensors(*p)
    zero = torch.zeros_like(p[0])
    one = torch.ones_like(p[0])
    e = lambda a: torch.polar(one, a)  # noqa: E731  e^{ia}
    cplx = lambda re: torch.complex(re, zero)  # noqa: E731
    if name == "RX":
        c, s = torch.cos(p[0] / 2), torch.sin(p[0] / 2)
        m = [[cplx(c), torch.complex(zero, -s)], [torch.complex(zero, -s), cplx(c)]]
    elif name == "RY":
        c, s = torch.cos(p[0] / 2), torch.sin(p[0] / 2)
        m = [[cplx(c), cplx(-s)], [cplx(s), cplx(c)]]
    elif name == "RZ":
        m = [[e(-p[0] / 2), cplx(zero)], [cplx(zero), e(p[0] / 2)]]
    elif name == "PhaseShift":
        m = [[cplx(one), cplx(zero)], [cplx(zero), e(p[0])]]
    elif name == "Rot":  # RZ(omega) RY(theta) RZ(phi)
        phi, theta, omega = p
        c, s = torch.cos(theta / 2), torch.sin(theta / 2)
        m = [[e(-(phi + omega) / 2) * c, -e((phi - omega) / 2) * s],
             [e(-(phi - omega) / 2) * s, e((phi + omega) / 2) * c]]
    elif name == "U3":
        theta, phi, delta = p
        c, s = torch.cos(theta / 2), torch.sin(theta / 2)
        m = [[cplx(c), -e(delta) * s], [e(phi) * s, e(phi + delta) * c]]
    else:
        raise KeyError(name)
    return torch.stack([torch.stack(row, -1) for row in m], -2)


FAST_GATES = ("RX", "RY", "RZ", "PhaseShift", "Rot", "U3")


def _monomial(U, tol=1e-12):
    """(column, value) per row if U has exactly one nonzero per row and column, else None."""
    nz = U.abs() > tol
    if not (nz.sum(1) == 1).all() or not (nz.sum(0) == 1).all():
        return None
    col = nz.int().argmax(1)
    return col, U[torch.arange(len(U)), col]


def _slot(sources):
    """One gate parameter across a group's wires, as a single gather where possible."""
    kinds = {src[0] for src in sources}
    if kinds == {"in"}:
        return ("in", torch.tensor([src[1] for src in sources]))
    if kinds == {"w"} and len({src[1] for src in sources}) == 1:
        return ("w", sources[0][1], torch.tensor([src[2] for src in sources]))
    if kinds == {"c"}:
        return ("c", torch.tensor([src[1] for src in sources], dtype=torch.float64))
    return ("mixed", sources)


def _group(entries):
    """[(wire, gates)] on distinct wires -> [(wires, specs)]: wires whose gate sequences have
    the same shape get their matrices built together, one batched call per gate position."""
    by_sig = {}
    for w, gates in entries:
        sig = tuple(("const", tuple(g[1].flatten().tolist())) if g[0] == "const" else (g[0], len(g[1]))
                    for g in gates)
        by_sig.setdefault(sig, []).append((w, gates))
    out = []
    for members in by_sig.values():
        specs = []
        for j, g in enumerate(members[0][1]):
            if g[0] == "const":
                specs.append(g)
            else:
                specs.append((g[0], [_slot([m[1][j][1][i] for m in members]) for i in range(len(g[1]))]))
        out.append(([w for w, _ in members], specs))
    return out


class _Plan:
    """A circuit's gate sequence with every parameter's source, fused for application.

    init:  groups for the first gates on each wire, while it is still unentangled: the
           state starts as the product of their |0> columns
    steps: ("u1s", groups)           single-qubit gates on distinct wires (they commute)
           ("mono", perm, phase, wires)   psi[:, j] <- phase[j] * psi[:, perm[j]]
           ("op", op, wires, sources)   anything else: op's matrix, with its parameters
                                        rebound to ``sources`` (constant ops: built once)
    groups: [(wires, specs)], specs = [("const", matrix) | (gate name, [slot per parameter])]
    sources: ("in", i) | ("w", key, flat index) | ("c", value)
    """

    def __init__(self, init, steps, n):
        self.init, self.steps, self.n, self._cache = init, steps, n, {}

    def tensors(self, device, cdtype):
        """Constants, permutations and gather indices on the right device and dtype (cached)."""
        key = (device, cdtype)
        if key not in self._cache:
            real = torch.float64 if cdtype == torch.complex128 else torch.float32

            def slot(sl):
                if sl[0] == "in":
                    return ("in", sl[1].to(device))
                if sl[0] == "w":
                    return ("w", sl[1], sl[2].to(device))
                if sl[0] == "c":
                    return ("c", sl[1].to(device, real).unsqueeze(-1))
                return sl

            def groups(gs):
                return [(wires, [("const", sp[1].to(device, cdtype)) if sp[0] == "const"
                                 else (sp[0], [slot(sl) for sl in sp[1]]) for sp in specs])
                        for wires, specs in gs]
            out = []
            for st in self.steps:
                if st[0] == "u1s":
                    out.append(("u1s", groups(st[1])))
                elif st[0] == "mono":
                    perm, phase = st[1], st[2]
                    ident = bool((perm == torch.arange(len(perm))).all())
                    ones = bool((phase == 1).all())
                    out.append(("mono", None if ident else perm.to(device),
                                None if ones else phase.to(device, cdtype)))
                elif not st[3]:  # constant gate without a fast form: its matrix, once
                    out.append(("const_op", torch.as_tensor(st[1].matrix(), dtype=torch.complex128)
                                .to(device, cdtype), st[2]))
                else:
                    out.append(st)
            e0 = torch.tensor([1, 0], dtype=cdtype, device=device)
            self._cache[key] = (groups(self.init), out, e0)
        return self._cache[key]


def _sentinels(n_qubits, weight_shapes, seed):
    """Inputs / weights whose every entry is a distinct random value, and a map from each
    value to where it sits. Two recordings with different draws tell a parameter passed
    through unchanged (same source in both) from one computed from several of them (e.g.
    ``w[0] - w[1]``, which a fixed spacing would make look constant)."""
    sizes = {k: int(torch.Size(s).numel()) for k, s in weight_shapes.items()}
    g = torch.Generator().manual_seed(seed)
    vals = 1000.0 + 1000.0 * torch.rand(n_qubits + sum(sizes.values()), generator=g, dtype=torch.float64)
    if len(set(vals.tolist())) < len(vals):
        raise ValueError("sentinel collision")
    sources = [("in", i) for i in range(n_qubits)]
    sources += [("w", k, j) for k in sorted(sizes) for j in range(sizes[k])]
    inputs, weights, start = vals[:n_qubits], {}, n_qubits
    for k in sorted(sizes):
        weights[k] = vals[start:start + sizes[k]].reshape(weight_shapes[k])
        start += sizes[k]
    return inputs, weights, dict(zip(vals.tolist(), sources))


def compile_plan(ops_fn, n_qubits, weight_shapes):
    """Plan for the fast path, or None if this circuit cannot be planned."""
    try:
        runs = []
        for seed in (0, 1):  # twice: a parameter must track its source
            inputs, weights, values = _sentinels(n_qubits, weight_shapes, seed)
            runs.append((record(ops_fn, inputs, weights), values))
    except Exception:
        return None
    (ops_a, val_a), (ops_b, val_b) = runs
    if len(ops_a) != len(ops_b):
        return None

    n = n_qubits
    idx = torch.arange(2 ** n)
    pending = {w: [] for w in range(n)}
    block = None  # [perm, phase, wires] of constant permutation/phase gates not yet emitted
    steps = []

    def emit_block():
        nonlocal block
        if block is not None:
            steps.append(("mono", block[0], block[1], sorted(block[2])))
            block = None

    def flush(w):
        if pending[w]:
            if block is not None and w in block[2]:
                emit_block()  # the pending gates on w come after the block's gates on w
            steps.append(("u1", w, pending[w]))
            pending[w] = []

    for a, b in zip(ops_a, ops_b):
        if a.name != b.name or a.wires.tolist() != b.wires.tolist() or a.num_params != b.num_params:
            return None
        sources = []
        for pa, pb in zip(a.parameters, b.parameters):
            if qml.math.ndim(pa) != 0:
                return None
            va, vb = float(pa), float(pb)
            if va in val_a and vb in val_b and val_a[va] == val_b[vb]:
                sources.append(val_a[va])
            elif va == vb and va not in val_a:
                sources.append(("c", va))
            else:
                return None  # the angle is computed from the parameters: not plannable
        wires = a.wires.tolist()
        if len(wires) == 1 and a.num_params == 0:
            pending[wires[0]].append(("const", torch.as_tensor(a.matrix(), dtype=torch.complex128)))
        elif len(wires) == 1 and a.name in FAST_GATES:
            pending[wires[0]].append((a.name, sources))
        elif len(wires) == 2 and a.num_params == 0 and (mono := _monomial(
                torch.as_tensor(a.matrix(), dtype=torch.complex128))) is not None:
            for w in wires:
                flush(w)
            if block is None:
                block = [idx.clone(), torch.ones(2 ** n, dtype=torch.complex128), set()]
            col, val = mono
            sh = [n - 1 - w for w in wires]                  # bit position of each wire
            row = (((idx >> sh[0]) & 1) << 1) | ((idx >> sh[1]) & 1)
            c = col[row]
            sigma = idx & ~((1 << sh[0]) | (1 << sh[1]))
            sigma = sigma | (((c >> 1) & 1) << sh[0]) | ((c & 1) << sh[1])
            block[0], block[1] = block[0][sigma], val[row] * block[1][sigma]
            block[2].update(wires)
        else:
            for w in wires:
                flush(w)
            emit_block()
            steps.append(("op", a, wires, sources))
    emit_block()
    for w in range(n):
        flush(w)
    # pre-multiply runs of constant single-qubit gates (e.g. H) at compile time
    fused = []
    for st in steps:
        if st[0] == "u1":
            gates = []
            for g in st[2]:
                if g[0] == "const" and gates and gates[-1][0] == "const":
                    gates[-1] = ("const", g[1] @ gates[-1][1])
                else:
                    gates.append(g)
            st = ("u1", st[1], gates)
        fused.append(st)
    # A wire's first step, if it is single-qubit, acts on |0> before anything else touches
    # that wire, so it commutes to the front: those wires start in a product state.
    init, rest, touched = [], [], set()
    for st in fused:
        if st[0] == "u1" and st[1] not in touched:
            init.append((st[1], st[2]))
        else:
            rest.append(st)
        touched.update([st[1]] if st[0] == "u1" else st[3] if st[0] == "mono" else st[2])
    # consecutive single-qubit steps act on distinct wires (a wire's gates are only emitted
    # when a two-qubit gate reaches it), so each run is applied as one batch of matrices
    steps = []
    for st in rest:
        if st[0] == "u1" and steps and steps[-1][0] == "u1s":
            steps[-1][1].append((st[1], st[2]))
        elif st[0] == "u1":
            steps.append(("u1s", [(st[1], st[2])]))
        else:
            steps.append(st)
    steps = [("u1s", _group(st[1])) if st[0] == "u1s" else st for st in steps]
    return _Plan(_group(init), steps, n)


def _apply_1q(psi, U, w, n):
    """U ([2, 2], or [N, 2, 2] per sample) on wire ``w`` of psi [N, 2^n]."""
    N = psi.shape[0]
    if U.dim() == 3:
        U = U.unsqueeze(1)                                   # [N, 1, 2, 2] against [N, L, 2, R]
    return (U @ psi.reshape(N, 2 ** w, 2, 2 ** (n - 1 - w))).reshape(N, -1)


def run_plan(plan, inputs, weights):
    """Apply a plan to inputs [N, n] (or [n]); returns the state [N, 2^n]."""
    if inputs.dim() == 1:
        inputs = inputs.unsqueeze(0)
    N, n = inputs.shape[0], plan.n
    real, cdtype = _dtypes(inputs)
    inputs = inputs.to(real)
    flat = {k: w.to(device=inputs.device, dtype=real).reshape(-1) for k, w in weights.items()}
    init, steps, e0 = plan.tensors(inputs.device, cdtype)

    def value(src):
        if src[0] == "in":
            return inputs[:, src[1]]
        if src[0] == "w":
            return flat[src[1]][src[2]]
        return torch.tensor(src[1], dtype=real, device=inputs.device)

    def slot(sl):  # one parameter for every wire of a group: [W, 1] or [W, N]
        if sl[0] == "in":
            return inputs[:, sl[1]].T
        if sl[0] == "w":
            return flat[sl[1]][sl[2]].unsqueeze(-1)
        if sl[0] == "c":
            return sl[1]
        return torch.stack([value(src).reshape(-1).expand(N) for src in sl[1]])

    def matrices(groups):  # {wire: U}, U = [2, 2] (constant) or [1 or N, 2, 2]
        out = {}
        for wires, specs in groups:
            U = None
            for sp in specs:
                G = sp[1] if sp[0] == "const" else _gate_2x2(sp[0], [slot(sl) for sl in sp[1]])
                U = G if U is None else G @ U  # gates in order: later ones on the left
            for k, w in enumerate(wires):
                out[w] = U if U.dim() == 2 else U[k]
        return out

    first = matrices(init)
    psi = None  # the product state: wire 0 is the most significant bit
    for w in range(n):
        v = first[w][..., :, 0] if w in first else e0     # U|0> = first column: [2] or [1|N, 2]
        psi = v.expand(N, 2) if psi is None else (psi.unsqueeze(-1) * v.unsqueeze(-2)).reshape(N, -1)
    for st in steps:
        if st[0] == "u1s":
            for w, U in matrices(st[1]).items():
                psi = _apply_1q(psi, U, w, n)
        elif st[0] == "mono":
            _, perm, phase = st
            if perm is not None:
                psi = psi[:, perm]
            if phase is not None:
                psi = psi * phase
        else:
            if st[0] == "const_op":
                U, wires = st[1], st[2]
            else:
                _, op, wires, sources = st
                U = bind_new_parameters(op, [value(src) for src in sources]).matrix()
                U = torch.as_tensor(U, device=inputs.device).to(cdtype)
            psi = _apply_matrix(psi.reshape(N, *[2] * n), U, wires, n).reshape(N, -1)
    return psi


class TorchQNode:
    """Callable with the same signature/output as the PennyLane qnode."""

    def __init__(self, ops_fn, n_qubits, measure="expval", fast=True):
        self.ops_fn, self.n_qubits, self.measure, self.fast = ops_fn, n_qubits, measure, fast
        self._plans = {}

    def plan(self, weights):
        key = tuple((k, tuple(w.shape)) for k, w in sorted(weights.items()))
        if key not in self._plans:
            self._plans[key] = compile_plan(self.ops_fn, self.n_qubits, dict(key)) if self.fast else None
        return self._plans[key]

    def __call__(self, inputs, **weights):
        single = inputs.dim() == 1
        plan = self.plan(weights)
        if plan is not None:
            psi = run_plan(plan, inputs, weights)
        else:
            psi = simulate_state(self.ops_fn, self.n_qubits, inputs, weights).reshape(-1, 2 ** self.n_qubits)
        if self.measure == "state":
            return psi[0] if single else psi
        z = expval_z(psi, self.n_qubits)
        if single:
            z = z[0]
        return tuple(z[..., i] for i in range(self.n_qubits))
