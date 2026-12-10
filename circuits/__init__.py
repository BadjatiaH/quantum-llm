"""Quantum circuit registry.

Mirrors the ``get_circuit(config) -> (qnode, weight_shapes)`` interface used by
the segmentation codebase, so circuits can be shared between projects.

Every qnode here takes ``inputs`` of shape ``[N, n_qubits]`` (or ``[n_qubits]``)
already scaled to rotation angles, plus its weight tensors as keyword arguments,
and returns a tuple of ``n_qubits`` Pauli-Z expectation values, each of shape
``[N]``. Batching uses PennyLane parameter broadcasting, so one call evaluates
all N circuits (N = B for a head, B*T for a per-token adapter).
"""
import pennylane as qml

from circuits.library import (
    qufex_circuit,
    qbnet_circuit,
    strongly_entangling_circuit,
    reupload_circuit,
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
        default.qubit      exact statevector sim, supports backprop (default)
        lightning.qubit    faster C++ sim, use diff_method='adjoint'
        ionq.simulator     IonQ cloud sim (pip install pennylane-ionq, set IONQ_API_KEY)
        ionq.qpu           IonQ hardware   (needs shots, diff_method='parameter-shift')
    """
    if shots is None:
        return qml.device(device, wires=n_qubits)
    return qml.device(device, wires=n_qubits, shots=shots)


def get_circuit(config):
    """Return ``(qnode, weight_shapes)`` for ``config['circuit']``.

    Config keys: circuit, n_qubits, n_layers, device, shots, diff_method.
    """
    name = config.get("circuit", "qufex_circuit")
    if name not in CIRCUIT_REGISTRY:
        raise ValueError(f"Unknown circuit '{name}'. Available: {list(CIRCUIT_REGISTRY)}")
    n_qubits = config.get("n_qubits", 8)
    n_layers = config.get("n_layers", 1)
    device = config.get("device", "default.qubit")
    shots = config.get("shots")
    diff_method = config.get("diff_method") or (
        "backprop" if device == "default.qubit" and shots is None else "parameter-shift"
    )

    circuit_fn, weight_shapes = CIRCUIT_REGISTRY[name](n_qubits, n_layers)
    dev = make_device(n_qubits, device, shots)
    qnode = qml.QNode(circuit_fn, dev, interface="torch", diff_method=diff_method)
    return qnode, weight_shapes
