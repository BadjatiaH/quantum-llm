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
        self.native = config.get("device", "default.qubit") == "torch"
        init_scale = config.get("quantum_init_scale", 0.01)
        self.weights = nn.ParameterDict({
            k: nn.Parameter(torch.randn(*shape) * init_scale) for k, shape in weight_shapes.items()
        })

    def forward(self, angles):
        dev, dtype = angles.device, angles.dtype
        if self.native:  # built-in torch simulator: stays on the model's device (GPU)
            out = self.qnode(angles.float(), **dict(self.weights.items()))
            return torch.stack(list(out), dim=-1).to(dtype)
        # PennyLane devices simulate on CPU; gradients still flow end-to-end.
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


def circuit_param_count(config):
    """Number of trainable circuit weights for ``config`` (no QNode built)."""
    from circuits import CIRCUIT_REGISTRY
    _, shapes = CIRCUIT_REGISTRY[config.get("circuit", "qufex_circuit")](
        config.get("n_qubits", 8), config.get("n_layers", 1))
    total = 0
    for s in shapes.values():
        n = 1
        for d in s:
            n *= d
        total += n
    return total


class MLPMixer(nn.Module):
    """Classical stand-in with a hidden layer.

    ``mixer_hidden``: an int, or ``"match"`` to size the hidden layer so the MLP
    has about as many parameters as the circuit it replaces (minimum 1 unit).
    """

    def __init__(self, config):
        super().__init__()
        n = config.get("n_qubits", 8)
        h = config.get("mixer_hidden", 2 * n)
        if h == "match":
            target = circuit_param_count(config)
            h = max(1, round((target - n) / (2 * n + 1)))
        self.net = nn.Sequential(nn.Linear(n, h), nn.GELU(), nn.Linear(h, n), nn.Tanh())

    def forward(self, angles):
        return self.net(angles)


class FourierMixer(nn.Module):
    """Classical trigonometric-polynomial model of the angles.

    A circuit that encodes each input with K rotations outputs a Fourier series
    with frequencies in {-K..K} per input. This mixer fits that series directly:

    ``fourier_mode: tensor``     all products over qubits of {1, cos(k a), sin(k a)},
                                 (2K+1)^n features. This is exactly the function
                                 class the circuit can express, with no quantum
                                 constraint on the coefficients.
    ``fourier_mode: separable``  {cos(k a_i), sin(k a_i)} per qubit, no cross terms.
                                 This is what a model without interactions can do.

    If quantum beats ``tensor``, the gain comes from the circuit's constraints
    (inductive bias or regularisation), not its expressivity. If ``separable``
    matches quantum, the cross-qubit interactions are not being used.
    """

    MAX_TENSOR_FEATURES = 20000

    def __init__(self, config):
        super().__init__()
        from circuits import max_frequency
        self.n = config.get("n_qubits", 8)
        self.K = config.get("fourier_degree") or max_frequency(config)
        self.mode = config.get("fourier_mode", "tensor")
        if self.mode == "tensor":
            n_feat = (2 * self.K + 1) ** self.n
            if n_feat > self.MAX_TENSOR_FEATURES:
                raise ValueError(f"tensor Fourier basis has {n_feat} features; "
                                 f"use fourier_mode=separable or fewer qubits")
        else:
            n_feat = 2 * self.K * self.n
        self.lin = nn.Linear(n_feat, self.n)
        self.register_buffer("k", torch.arange(1, self.K + 1, dtype=torch.float32))

    def _per_qubit(self, angles):
        ka = angles.unsqueeze(-1) * self.k                  # [N, n, K]
        return torch.cos(ka), torch.sin(ka)

    def forward(self, angles):
        cos, sin = self._per_qubit(angles)
        if self.mode != "tensor":
            return self.lin(torch.cat([cos, sin], dim=-1).flatten(1))
        basis = torch.cat([torch.ones_like(cos[..., :1]), cos, sin], dim=-1)  # [N, n, 2K+1]
        feats = basis[:, 0]
        for q in range(1, self.n):                           # running outer product
            feats = (feats.unsqueeze(-1) * basis[:, q].unsqueeze(1)).flatten(1)
        return self.lin(feats)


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
    "fourier": FourierMixer,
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
