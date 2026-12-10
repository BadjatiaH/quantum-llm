"""Circuit definitions.

Each builder takes ``(n_qubits, n_layers)`` and returns ``(circuit_fn, weight_shapes)``.
``circuit_fn(inputs, **weights)`` must be wrapped in a QNode by ``get_circuit``.

NOTE: qufex_circuit and qbnet_circuit are re-implemented from the summaries in
the segmentation repo's docstrings (QuFeX: H + RZ encoding, split RX/RZ and RX/RY
trainable blocks, CZ ring; QB-Net: RY encoding, U3 layers, open CNOT ladder).
If your circuits.py differs, drop your versions in here: the interface matches.
"""
import pennylane as qml


def _angle(inputs, i):
    # Works for both a single sample [n_qubits] and a batch [N, n_qubits].
    return inputs[..., i]


# ---------------------------------------------------------------------------
# QuFeX (Jain & Kalev 2025)
# ---------------------------------------------------------------------------
def qufex_circuit(n_qubits, n_layers):
    if n_qubits % 2:
        raise ValueError("qufex_circuit needs an even number of qubits")
    half = n_qubits // 2
    weight_shapes = {
        "weights_u1": (n_layers, half, 2),  # RX, RZ on the first half
        "weights_u2": (n_layers, half, 2),  # RX, RY on the second half
    }

    def circuit(inputs, weights_u1, weights_u2):
        # X-basis angle embedding: H then RZ(x)
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
            qml.RZ(_angle(inputs, i), wires=i)
        for layer in range(n_layers):
            for j in range(half):
                qml.RX(weights_u1[layer, j, 0], wires=j)
                qml.RZ(weights_u1[layer, j, 1], wires=j)
                qml.RX(weights_u2[layer, j, 0], wires=half + j)
                qml.RY(weights_u2[layer, j, 1], wires=half + j)
            for i in range(n_qubits):  # CZ ring
                qml.CZ(wires=[i, (i + 1) % n_qubits])
        return tuple(qml.expval(qml.PauliZ(i)) for i in range(n_qubits))

    return circuit, weight_shapes


# ---------------------------------------------------------------------------
# QB-Net (Xu, Zhao & Li 2025)
# ---------------------------------------------------------------------------
def qbnet_circuit(n_qubits, n_layers):
    weight_shapes = {"weights": (n_layers, n_qubits, 3)}

    def circuit(inputs, weights):
        for i in range(n_qubits):
            qml.RY(_angle(inputs, i), wires=i)
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.U3(weights[layer, i, 0], weights[layer, i, 1], weights[layer, i, 2], wires=i)
            for i in range(n_qubits - 1):  # open CNOT ladder
                qml.CNOT(wires=[i, i + 1])
        return tuple(qml.expval(qml.PauliZ(i)) for i in range(n_qubits))

    return circuit, weight_shapes


# ---------------------------------------------------------------------------
# Strongly entangling layers (PennyLane template)
# ---------------------------------------------------------------------------
def strongly_entangling_circuit(n_qubits, n_layers):
    weight_shapes = {"weights": (n_layers, n_qubits, 3)}

    def circuit(inputs, weights):
        for i in range(n_qubits):
            qml.RY(_angle(inputs, i), wires=i)
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return tuple(qml.expval(qml.PauliZ(i)) for i in range(n_qubits))

    return circuit, weight_shapes


# ---------------------------------------------------------------------------
# Data re-uploading (in the spirit of IonQ's LLM fine-tuning paper)
# ---------------------------------------------------------------------------
def reupload_circuit(n_qubits, n_layers):
    """Re-encode the input before every variational layer, with long-range
    entanglers (CNOT from qubit i to i + n/2) in addition to a nearest-neighbour ring."""
    weight_shapes = {"weights": (n_layers, n_qubits, 3)}

    def circuit(inputs, weights):
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(_angle(inputs, i), wires=i)
                qml.Rot(weights[layer, i, 0], weights[layer, i, 1], weights[layer, i, 2], wires=i)
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])
            if n_qubits >= 4:
                for i in range(n_qubits // 2):
                    qml.CNOT(wires=[i, i + n_qubits // 2])
        return tuple(qml.expval(qml.PauliZ(i)) for i in range(n_qubits))

    return circuit, weight_shapes
