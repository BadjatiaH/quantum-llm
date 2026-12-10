"""Quantum building blocks for transformer hidden states.

Token-level analogue of ``QuFeXBottleneck`` / ``QBNetBottleneck`` from the
segmentation repo: there the circuit ran once per spatial location (B*H*W);
here it runs once per token (B*T) or once per sequence (B).

    [N, D]  ->  staged compression  D -> D//4 -> n_qubits
            ->  tanh(.) * pi        (rotation angles)
            ->  mixer               (quantum circuit, or a classical stand-in)
            ->  expansion           n_qubits -> D//4 -> D
            ->  gate * (.) + x      (residual, gate zero-initialised)

Swapping the mixer is how the ablations work: the same compression/expansion
with a parameter-matched classical layer, or with no mixer at all, shows how
much of any gain actually comes from the circuit.
"""
import warnings

import torch
from torch import nn

from circuits import get_circuit


def to_angles(x):
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.tanh(x) * torch.pi


# ---------------------------------------------------------------------------
# Mixers: [N, n_qubits] -> [N, n_qubits]
# ---------------------------------------------------------------------------
class QuantumMixer(nn.Module):
    """Wraps a registry circuit with trainable weights as nn.Parameters."""

    def __init__(self, config):
        super().__init__()
        self.n_qubits = config.get("n_qubits", 8)
        self.qnode, weight_shapes = get_circuit(config)
        init_scale = config.get("quantum_init_scale", 0.01)
        self.weights = nn.ParameterDict({
            k: nn.Parameter(torch.randn(*shape) * init_scale) for k, shape in weight_shapes.items()
        })

    def forward(self, angles):
        # default.qubit simulates on CPU; gradients still flow end-to-end.
        dev, dtype = angles.device, angles.dtype
        out = self.qnode(angles.float().cpu(), **{k: w.cpu() for k, w in self.weights.items()})
        out = torch.stack(list(out), dim=-1)
        return out.to(dev, dtype)


class LinearMixer(nn.Module):
    """Classical stand-in: cos() of a linear map, bounded to [-1, 1] like <Z>."""

    def __init__(self, config):
        super().__init__()
        n = config.get("n_qubits", 8)
        self.lin = nn.Linear(n, n)

    def forward(self, angles):
        return torch.cos(self.lin(angles))


class MLPMixer(nn.Module):
    """Classical stand-in with a hidden layer; ``mixer_hidden`` sets its size."""

    def __init__(self, config):
        super().__init__()
        n = config.get("n_qubits", 8)
        h = config.get("mixer_hidden", 2 * n)
        self.net = nn.Sequential(nn.Linear(n, h), nn.GELU(), nn.Linear(h, n), nn.Tanh())

    def forward(self, angles):
        return self.net(angles)


class IdentityMixer(nn.Module):
    """Ablation: no mixing at all, just the bounded angle features."""

    def __init__(self, config):
        super().__init__()

    def forward(self, angles):
        return torch.cos(angles)


MIXERS = {
    "quantum": QuantumMixer,
    "linear": LinearMixer,
    "mlp": MLPMixer,
    "identity": IdentityMixer,
}


def build_mixer(config):
    kind = config.get("mixer", "quantum")
    if kind not in MIXERS:
        raise ValueError(f"Unknown mixer '{kind}'. Available: {list(MIXERS)}")
    return MIXERS[kind](config)


# ---------------------------------------------------------------------------
# Compression / expansion around a mixer
# ---------------------------------------------------------------------------
class Compressor(nn.Module):
    """Staged compression D -> D//4 -> n_qubits, then angle scaling."""

    def __init__(self, d_model, n_qubits):
        super().__init__()
        mid = max(d_model // 4, n_qubits)
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, mid),
            nn.GELU(),
            nn.Linear(mid, n_qubits),
            nn.LayerNorm(n_qubits),
        )

    def forward(self, x):
        return to_angles(self.net(x))


class QuantumBottleneck(nn.Module):
    """Residual quantum block for hidden states of shape [..., D].

    The output gate starts at zero, so inserting this into a pretrained LLM
    leaves its behaviour unchanged at step 0 (important for generation).
    """

    def __init__(self, d_model, config):
        super().__init__()
        self.n_qubits = config.get("n_qubits", 8)
        mid = max(d_model // 4, self.n_qubits)
        self.compress = Compressor(d_model, self.n_qubits)
        self.mixer = build_mixer(config)
        self.expand = nn.Sequential(nn.Linear(self.n_qubits, mid), nn.GELU(), nn.Linear(mid, d_model))
        self.gate = nn.Parameter(torch.full((d_model,), float(config.get("gate_init", 0.0))))
        self.fallback_on_error = config.get("fallback_on_error", False)
        self.fallback_count = 0

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])  # [N, D], N = B*T for per-token use
        try:
            q = self.mixer(self.compress(flat))
        except Exception as e:  # opt-in, like the U-Net bottleneck's fallback
            if not self.fallback_on_error:
                raise
            self.fallback_count += 1
            warnings.warn(f"[QuantumBottleneck] mixer failed (#{self.fallback_count}): {e!r}")
            return x
        out = self.expand(q).reshape(shape)
        return x + self.gate * out
