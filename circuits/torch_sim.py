"""Minimal batched statevector simulator in plain PyTorch.

It runs the *same* ``ops_fn`` circuit definitions as the PennyLane path: the
gates are recorded with PennyLane's queuing (no device involved) and applied as
batched matrices to a ``[N, 2, ..., 2]`` state tensor. Everything stays a torch
op, so it is differentiable with backprop and runs on the GPU.

Why: for 4-12 qubits the cost of ``default.qubit`` is mostly Python overhead
per call, and it simulates on the CPU. This path is ~2x faster on CPU and keeps
the head on the GPU, which matters for the per-token LM adapter (B*T circuits).
Exactness against PennyLane is checked in tests/test_models.py.
"""
import pennylane as qml
import torch

_CONST_CACHE = {}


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
        key = (op.name, device, dtype)
        if key not in _CONST_CACHE:
            _CONST_CACHE[key] = torch.as_tensor(op.matrix(), device=device).to(dtype)
        return _CONST_CACHE[key]
    return torch.as_tensor(op.matrix(), device=device).to(dtype)


def simulate_state(ops_fn, n_qubits, inputs, weights):
    """Return the state as a tensor [N, 2, ..., 2] (n_qubits trailing axes)."""
    single = inputs.dim() == 1
    if single:
        inputs = inputs.unsqueeze(0)
    N, n = inputs.shape[0], n_qubits
    real = torch.float64 if inputs.dtype == torch.float64 else torch.float32
    cdtype = torch.complex128 if real == torch.float64 else torch.complex64
    inputs = inputs.to(real)
    weights = {k: w.to(device=inputs.device, dtype=real) for k, w in weights.items()}

    psi = torch.zeros(N, 2 ** n, dtype=cdtype, device=inputs.device)
    psi[:, 0] = 1
    psi = psi.reshape(N, *[2] * n)
    for op in record(ops_fn, inputs, weights):
        U = _matrix(op, inputs.device, cdtype)
        k = len(op.wires)
        src = [1 + w for w in op.wires]
        dst = list(range(n + 1 - k, n + 1))
        p = torch.movedim(psi, src, dst).reshape(N, -1, 2 ** k)
        p = p @ U.transpose(-1, -2)  # works for [d, d] and broadcast [N, d, d]
        psi = torch.movedim(p.reshape(N, *[2] * n), dst, src)
    return psi


def expval_z(psi, n_qubits):
    """<Z_i> for each qubit: [N, n_qubits]."""
    prob = psi.real ** 2 + psi.imag ** 2
    outs = []
    for i in range(n_qubits):
        m = prob.transpose(1, 1 + i).reshape(prob.shape[0], 2, -1).sum(-1)
        outs.append(m[:, 0] - m[:, 1])
    return torch.stack(outs, -1)


class TorchQNode:
    """Callable with the same signature/output as the PennyLane qnode."""

    def __init__(self, ops_fn, n_qubits, measure="expval"):
        self.ops_fn, self.n_qubits, self.measure = ops_fn, n_qubits, measure

    def __call__(self, inputs, **weights):
        single = inputs.dim() == 1
        psi = simulate_state(self.ops_fn, self.n_qubits, inputs, weights)
        if self.measure == "state":
            out = psi.reshape(psi.shape[0], -1)
            return out[0] if single else out
        z = expval_z(psi, self.n_qubits)
        if single:
            z = z[0]
        return tuple(z[..., i] for i in range(self.n_qubits))
