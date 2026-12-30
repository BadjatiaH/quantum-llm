"""Quantum circuit registry: ``get_circuit(config) -> (qnode, weight_shapes)``.

Every qnode takes ``inputs`` of shape ``[N, n_qubits]`` (or ``[n_qubits]``),
already scaled to rotation angles, plus its weight tensors as keyword arguments.
By default it returns a tuple of ``n_qubits`` Pauli-Z expectation values, each
of shape ``[N]``. One call evaluates all N circuits: PennyLane parameter
broadcasting, or the built-in simulator's batched state (``device: torch``).
"""
import pennylane as qml

from circuits.library import (
    ENCODINGS_PER_QUBIT,
    qbnet_circuit,
    qufex_circuit,
    reupload_circuit,
    strongly_entangling_circuit,
)

CIRCUIT_REGISTRY = {
    "qufex_circuit": qufex_circuit,
    "qbnet_circuit": qbnet_circuit,
    "strongly_entangling": strongly_entangling_circuit,
    "reupload_circuit": reupload_circuit,
}


def make_device(n_qubits, device="default.qubit", shots=None):
    """Build a PennyLane device.

    ``device`` examples:
        torch              built-in PyTorch statevector sim (circuits/torch_sim.py):
                           exact, backprop, runs on the GPU; not a PennyLane device
        default.qubit      exact statevector sim, supports backprop (default)
        lightning.qubit    faster C++ sim (diff_method defaults to 'adjoint')
        ionq.simulator     IonQ cloud sim (pip install pennylane-ionq, set IONQ_API_KEY)
        ionq.qpu           IonQ hardware   (needs shots, diff_method='parameter-shift')
    """
    if shots is None:
        return qml.device(device, wires=n_qubits)
    return qml.device(device, wires=n_qubits, shots=shots)


def get_circuit(config, measure="expval"):
    """Return ``(qnode, weight_shapes)`` for ``config['circuit']``.

    Config keys: circuit, n_qubits, n_layers, entangle, device, shots, diff_method.
    ``measure='state'`` returns the statevector instead (for diagnostics).
    """
    name = config.get("circuit", "qufex_circuit")
    if name not in CIRCUIT_REGISTRY:
        raise ValueError(f"Unknown circuit '{name}'. Available: {list(CIRCUIT_REGISTRY)}")
    n_qubits = config.get("n_qubits", 8)
    n_layers = config.get("n_layers", 1)
    device = config.get("device", "default.qubit")
    ops, weight_shapes = CIRCUIT_REGISTRY[name](n_qubits, n_layers, entangle=config.get("entangle", True))

    if device == "torch":
        if config.get("shots") and measure != "state":
            raise ValueError("device=torch is exact (no shots); use default.qubit for finite shots")
        from circuits.torch_sim import TorchQNode
        return TorchQNode(ops, n_qubits, measure), weight_shapes

    shots = None if measure == "state" else config.get("shots")
    if measure == "state":
        diff_method = "backprop"  # diagnostics only: exact state on default.qubit
    else:
        diff_method = config.get("diff_method") or default_diff_method(device, shots)

    if measure == "state":
        def circuit(inputs, **weights):
            ops(inputs, **weights)
            return qml.state()
    else:
        def circuit(inputs, **weights):
            ops(inputs, **weights)
            return tuple(qml.expval(qml.PauliZ(i)) for i in range(n_qubits))

    dev_name = device if measure != "state" else "default.qubit"
    if shots is not None and hasattr(qml, "set_shots"):  # PennyLane >= 0.42: shots live on the QNode
        qnode = qml.set_shots(qml.QNode(circuit, make_device(n_qubits, dev_name), interface="torch",
                                        diff_method=diff_method), shots=shots)
    else:
        qnode = qml.QNode(circuit, make_device(n_qubits, dev_name, shots), interface="torch",
                          diff_method=diff_method)
    if diff_method != "backprop":
        # The batch is broadcast over the input angles, and those are trainable (they come
        # from the compressor). Parameter-shift cannot differentiate broadcast tapes w.r.t.
        # broadcast parameters, so split the batch into one tape per sample first.
        qnode = qml.transforms.broadcast_expand(qnode)
    return qnode, weight_shapes


def default_diff_method(device, shots=None):
    """backprop for exact default.qubit, adjoint for exact lightning devices, else
    parameter-shift (finite shots, IonQ simulator / hardware)."""
    if shots is None and device == "default.qubit":
        return "backprop"
    if shots is None and device.startswith("lightning."):
        return "adjoint"
    return "parameter-shift"


def max_frequency(config):
    """Highest frequency per input in the circuit's Fourier series."""
    return ENCODINGS_PER_QUBIT[config.get("circuit", "qufex_circuit")](config.get("n_layers", 1))


def param_counts(config):
    """(all, effective) circuit weights for ``config``. A weight is effective if the outputs
    depend on it: a Z rotation in the last layer, followed only by gates that commute with
    Z (CZ, or CNOTs, which map Z-products to Z-products) and the <Z> readout, is not, and
    every library circuit has some (qufex at 8 qubits: 4 of 32; the others: one per qubit).
    Measured once per circuit shape: gradients at random points, in float64. Above 16
    qubits that simulation is costly, so every weight is counted as effective."""
    key = (config.get("circuit", "qufex_circuit"), config.get("n_qubits", 8), config.get("n_layers", 1),
           bool(config.get("entangle", True)))
    if key not in _PARAM_COUNTS:
        _PARAM_COUNTS[key] = _count_params(*key)
    return _PARAM_COUNTS[key]


_PARAM_COUNTS = {}


def has_cross_terms(config):
    """Whether the circuit's outputs contain products of different inputs' terms (are not
    sums of one-input functions): such functions need the full Fourier basis
    (fourier_head); the others are in fourier_sep_head's class. False for a product circuit
    (entangle: false), and for qufex with 1 layer, whose only CZ ring commutes with the <Z>
    readout. Measured once per circuit shape, like param_counts: mixed second derivatives
    of a random combination of the outputs at random points. Above 16 qubits that is
    costly, so ``entangle`` decides."""
    key = (config.get("circuit", "qufex_circuit"), config.get("n_qubits", 8), config.get("n_layers", 1),
           bool(config.get("entangle", True)))
    if key not in _CROSS_TERMS:
        _CROSS_TERMS[key] = _measure_cross_terms(*key)
    return _CROSS_TERMS[key]


_CROSS_TERMS = {}


def _measure_cross_terms(name, n_qubits, n_layers, entangle):
    import math
    import torch
    if not entangle or n_qubits < 2:
        return False
    if n_qubits > 16:
        return True
    qnode, shapes = get_circuit({"circuit": name, "n_qubits": n_qubits, "n_layers": n_layers,
                                 "entangle": entangle, "device": "torch"})
    g = torch.Generator().manual_seed(0)
    off_diagonal = ~torch.eye(n_qubits, dtype=torch.bool)
    with torch.enable_grad():
        for _ in range(4):
            w = {k: torch.rand(s, generator=g, dtype=torch.float64) * 2 * math.pi for k, s in sorted(shapes.items())}
            r = torch.randn(n_qubits, generator=g, dtype=torch.float64)
            x = (torch.rand(n_qubits, generator=g, dtype=torch.float64) * 2 - 1) * math.pi

            def combined(x):
                return (torch.stack(list(qnode(x[None], **w)), -1)[0] * r).sum()
            if torch.autograd.functional.hessian(combined, x)[off_diagonal].abs().max() > 1e-9:
                return True
    return False


def _count_params(name, n_qubits, n_layers, entangle):
    import math
    import torch
    if n_qubits > 16:
        _, shapes = CIRCUIT_REGISTRY[name](n_qubits, n_layers, entangle=entangle)
        total = sum(math.prod(s) for s in shapes.values())
        return total, total
    qnode, shapes = get_circuit({"circuit": name, "n_qubits": n_qubits, "n_layers": n_layers,
                                 "entangle": entangle, "device": "torch"})
    keys = sorted(shapes)
    g = torch.Generator().manual_seed(0)
    live = {k: torch.zeros(shapes[k], dtype=torch.bool) for k in keys}
    with torch.enable_grad():  # models are also built under no_grad (diagnose.py)
        for _ in range(4):  # a random combination of the outputs, at 4 random points
            w = {k: (torch.rand(shapes[k], generator=g, dtype=torch.float64) * 2 * math.pi).requires_grad_()
                 for k in keys}
            x = (torch.rand(1, n_qubits, generator=g, dtype=torch.float64) * 2 - 1) * math.pi
            r = torch.randn(n_qubits, generator=g, dtype=torch.float64)
            out = torch.stack(list(qnode(x, **w)), -1)[0]
            for k, grad in zip(keys, torch.autograd.grad((out * r).sum(), [w[k] for k in keys])):
                live[k] |= grad.abs() > 1e-9
    return sum(v.numel() for v in live.values()), sum(int(v.sum()) for v in live.values())
