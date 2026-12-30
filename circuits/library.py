"""Circuit definitions.

Each builder takes ``(n_qubits, n_layers, entangle=True)`` and returns
``(ops_fn, weight_shapes)``. ``ops_fn(inputs, **weights)`` applies gates only;
``get_circuit`` adds the measurement (Pauli-Z expvals, or the state for diagnostics).

``entangle=False`` drops every two-qubit gate. The circuit then prepares a
product state, every qubit evolves independently, and each output <Z_i> depends
only on input i. Comparing a circuit with and without entanglement is the most
direct test of whether entanglement is behind an advantage.

QuFeX and QB-Net are re-implemented from short descriptions of the circuits, not
from the authors' code. If you have the reference implementations, replace them
here: a builder with the same signature is all the rest of the code needs.
"""
import pennylane as qml


def _angle(inputs, i):
    # Works for a single sample [n_qubits] and a batch [N, n_qubits].
    return inputs[..., i]


def _cz_ring(n):
    # Each edge once: for n = 2 the "ring" 0-1-0 would apply CZ(0,1) twice, and
    # CZ is symmetric and self-inverse, so the pair cancels to the identity.
    for i in range(n if n > 2 else n - 1):
        qml.CZ(wires=[i, (i + 1) % n])


def _cnot_ladder(n):
    for i in range(n - 1):
        qml.CNOT(wires=[i, i + 1])


# ---------------------------------------------------------------------------
# QuFeX (Jain & Kalev 2025)
# ---------------------------------------------------------------------------
def qufex_circuit(n_qubits, n_layers, entangle=True):
    if n_qubits % 2:
        raise ValueError("qufex_circuit needs an even number of qubits")
    half = n_qubits // 2
    weight_shapes = {"weights_u1": (n_layers, half, 2), "weights_u2": (n_layers, half, 2)}

    def ops(inputs, weights_u1, weights_u2):
        for i in range(n_qubits):  # X-basis angle embedding
            qml.Hadamard(wires=i)
            qml.RZ(_angle(inputs, i), wires=i)
        for layer in range(n_layers):
            for j in range(half):
                qml.RX(weights_u1[layer, j, 0], wires=j)
                qml.RZ(weights_u1[layer, j, 1], wires=j)
                qml.RX(weights_u2[layer, j, 0], wires=half + j)
                qml.RY(weights_u2[layer, j, 1], wires=half + j)
            if entangle:
                _cz_ring(n_qubits)

    return ops, weight_shapes


# ---------------------------------------------------------------------------
# QB-Net (Xu, Zhao & Li 2025)
# ---------------------------------------------------------------------------
def qbnet_circuit(n_qubits, n_layers, entangle=True):
    weight_shapes = {"weights": (n_layers, n_qubits, 3)}

    def ops(inputs, weights):
        for i in range(n_qubits):
            qml.RY(_angle(inputs, i), wires=i)
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.U3(weights[layer, i, 0], weights[layer, i, 1], weights[layer, i, 2], wires=i)
            if entangle:
                _cnot_ladder(n_qubits)

    return ops, weight_shapes


# ---------------------------------------------------------------------------
# Strongly entangling layers (PennyLane template)
# ---------------------------------------------------------------------------
def strongly_entangling_circuit(n_qubits, n_layers, entangle=True):
    weight_shapes = {"weights": (n_layers, n_qubits, 3)}

    def ops(inputs, weights):
        for i in range(n_qubits):
            qml.RY(_angle(inputs, i), wires=i)
        if entangle:
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        else:
            for layer in range(n_layers):
                for i in range(n_qubits):
                    qml.Rot(weights[layer, i, 0], weights[layer, i, 1], weights[layer, i, 2], wires=i)

    return ops, weight_shapes


# ---------------------------------------------------------------------------
# Data re-uploading (in the spirit of IonQ's LLM fine-tuning paper)
# ---------------------------------------------------------------------------
def reupload_circuit(n_qubits, n_layers, entangle=True):
    """Re-encode the input before every layer, so each qubit sees frequencies up
    to n_layers. Entanglers: nearest-neighbour ring plus long-range CNOTs."""
    weight_shapes = {"weights": (n_layers, n_qubits, 3)}

    def ops(inputs, weights):
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(_angle(inputs, i), wires=i)
                qml.Rot(weights[layer, i, 0], weights[layer, i, 1], weights[layer, i, 2], wires=i)
            if entangle and n_qubits > 1:
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
                if n_qubits >= 4:
                    for i in range(n_qubits // 2):
                        qml.CNOT(wires=[i, i + n_qubits // 2])

    return ops, weight_shapes


# Max frequency per qubit in the circuit's output, used to size Fourier baselines.
ENCODINGS_PER_QUBIT = {
    "qufex_circuit": lambda n_layers: 1,
    "qbnet_circuit": lambda n_layers: 1,
    "strongly_entangling": lambda n_layers: 1,
    "reupload_circuit": lambda n_layers: n_layers,
}
