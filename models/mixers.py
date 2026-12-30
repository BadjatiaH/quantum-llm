"""The mixer, the one part that differs between compared models, and the layers around it.

Every compressed model, classification head or LM adapter, is

    hidden state [N, D] -> Compressor   D -> D//4 -> n_qubits, then tanh(.) * pi: rotation angles
                        -> mixer        n_qubits angles -> n_qubits outputs
                        -> output       head: Linear(n_qubits -> classes)          (models/classifiers.py)
                                        adapter: n_qubits -> D//4 -> D, then
                                        x + gate * (.), gate starting at 0     (CompressedAdapter)

Mixers (the config's ``mixer``):

    quantum   a parameterised circuit; outputs <Z_i> of every qubit          QuantumMixer
    fourier   a trigonometric polynomial in the angles: the function class
              of the circuit, with free (or constrained) coefficients        FourierMixer
    mlp       a small MLP                                                    MLPMixer
    linear    cos(Linear(angles))                                            LinearMixer
    identity  cos(angles), no weights: is it the circuit or the compression? IdentityMixer

A head runs its mixer once per sentence, an LM adapter once per token (B*T per
forward pass). Since the compressor and output layer are shared, and start from the
same weights at a seed (``build_mixer(..., isolated=True)``), a comparison between
two such models measures the mixer alone.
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
        self.n_effective = circuit_param_count(config)  # weights the outputs depend on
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


def circuit_param_count(config, effective=True):
    """Circuit weights for ``config``: by default only those the outputs depend on
    (``circuits.param_counts``; the default circuit has 32, of which 28 are effective),
    which is what a parameter-matched classical model should match."""
    from circuits import param_counts
    total, live = param_counts(config)
    return live if effective else total


class MLPMixer(nn.Module):
    """Classical stand-in with a hidden layer.

    ``mixer_hidden``: an int, or ``"match"`` to size the hidden layer so the MLP
    has about as many parameters as the circuit it replaces has effective weights
    (minimum 1 unit).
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
    with frequencies in {-K..K} per input. This mixer fits that series directly.
    Per qubit the basis is b_i(a) = [1, cos(k a_i), sin(k a_i)]_{k=1..K}.

    ``fourier_mode``:
      tensor     all products over qubits of b_i, (2K+1)^n features, then Linear.
                 Exactly the function class the circuit can express, with free
                 coefficients. If quantum beats this, the gain is inductive bias
                 or regularisation, not expressivity.
      separable  per-qubit terms only (no cross-qubit products).
      lowrank    tensor features -> Linear(F, r) -> Linear(r, n): coefficient
                 matrix of rank <= r (``fourier_rank``).
      cp         CP-factorised coefficients: out_j = sum_r C_jr prod_i <u_ri, b_i(a_i)>.
                 Same function class as ``tensor`` when the rank is large, but
                 with n*(2K+1)*R + n*R parameters; ``fourier_rank: match`` picks
                 R so the count is close to the circuit's effective weights. This is the
                 parameter-matched classical surrogate for the few-parameters
                 (Caro-bound) explanation of a low-data advantage.

    Regularisers, added to the loss via ``penalty()`` (tune them with --tune):
      mixer_l2            lambda * ||W||^2 over all mixer weights (set on the head)
      fourier_spectral    lambda * sum_f deg(f)^p * ||W_f||^2, deg = total frequency
                          sum_i |k_i| of feature f (tensor/lowrank/separable),
                          p = ``fourier_spectral_power`` (default 2). Pushes the
                          model to low-order, low-frequency functions, which is the
                          simplicity bias a shallow circuit is argued to have.
    """

    MAX_TENSOR_FEATURES = 20000

    def __init__(self, config):
        super().__init__()
        from circuits import max_frequency
        self.n = n = config.get("n_qubits", 8)
        self.K = K = config.get("fourier_degree") or max_frequency(config)
        self.mode = config.get("fourier_mode", "tensor")
        self.spectral = float(config.get("fourier_spectral", 0.0) or 0.0)
        self.spectral_power = config.get("fourier_spectral_power", 2)
        self.register_buffer("k", torch.arange(1, K + 1, dtype=torch.float32))
        per_qubit_deg = torch.cat([torch.zeros(1), self.k, self.k])            # [2K+1]

        if self.mode in ("tensor", "lowrank"):
            n_feat = (2 * K + 1) ** n
            if n_feat > self.MAX_TENSOR_FEATURES:
                raise ValueError(f"tensor Fourier basis has {n_feat} features; "
                                 f"use fourier_mode=separable/cp or fewer qubits")
            deg = per_qubit_deg
            for _ in range(1, n):                                              # same order as forward
                deg = (deg.unsqueeze(-1) + per_qubit_deg.unsqueeze(0)).flatten()
            self.register_buffer("degree", deg)
            if self.mode == "tensor":
                self.lin = nn.Linear(n_feat, n)
            else:
                r = int(config.get("fourier_rank", 4))
                self.proj = nn.Linear(n_feat, r, bias=False)
                self.lin = nn.Linear(r, n)
        elif self.mode == "separable":
            self.register_buffer("degree", torch.cat([self.k, self.k]).repeat(n))  # matches flatten order
            self.lin = nn.Linear(2 * K * n, n)
        elif self.mode == "cp":
            if self.spectral:
                warnings.warn("fourier_spectral has no effect with fourier_mode=cp (its coefficients are "
                              "factorised, not one per frequency)", stacklevel=2)
            r = config.get("fourier_rank", "match")
            if r == "match":
                target = circuit_param_count(config)
                r = max(1, round(target / (n * (2 * K + 1) + n)))
            self.rank = int(r)
            u = torch.randn(self.rank, n, 2 * K + 1) * 0.1
            u[..., 0] += 1.0                                                   # factors start near 1
            self.u = nn.Parameter(u)
            self.lin = nn.Linear(self.rank, n, bias=False)
        else:
            raise ValueError(f"unknown fourier_mode '{self.mode}'")

    def _per_qubit(self, angles):
        ka = angles.unsqueeze(-1) * self.k                  # [N, n, K]
        return torch.cos(ka), torch.sin(ka)

    def _basis(self, angles):
        cos, sin = self._per_qubit(angles)
        return torch.cat([torch.ones_like(cos[..., :1]), cos, sin], dim=-1)   # [N, n, 2K+1]

    def tensor_features(self, angles):
        basis = self._basis(angles)
        feats = basis[:, 0]
        for q in range(1, self.n):                           # running outer product
            feats = (feats.unsqueeze(-1) * basis[:, q].unsqueeze(1)).flatten(1)
        return feats

    def forward(self, angles):
        if self.mode == "separable":
            cos, sin = self._per_qubit(angles)
            return self.lin(torch.cat([cos, sin], dim=-1).flatten(1))
        if self.mode == "cp":
            factors = torch.einsum("nqb,rqb->nrq", self._basis(angles), self.u)  # [N, R, n]
            return self.lin(factors.prod(-1))
        feats = self.tensor_features(angles)
        if self.mode == "lowrank":
            return self.lin(self.proj(feats))
        return self.lin(feats)

    def penalty(self):
        if not self.spectral or self.mode == "cp":
            return None
        w = self.lin.weight if self.mode in ("tensor", "separable") else self.proj.weight  # [out, F]
        return self.spectral * ((self.degree ** self.spectral_power) * (w ** 2).sum(0)).sum()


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


def build_mixer(config, isolated=False):
    """The mixer named by ``config['mixer']``. ``isolated``: initialise it from a fork of the
    global RNG, so the layers built after it start from the same weights whichever mixer
    it is (each mixer draws a different amount of randomness): models compared at a seed
    then differ, at initialisation too, only in the mixer."""
    kind = config.get("mixer", "quantum")
    if kind not in MIXERS:
        raise ValueError(f"Unknown mixer '{kind}'. Available: {list(MIXERS)}")
    if not isolated:
        return MIXERS[kind](config)
    with torch.random.fork_rng(devices=[]):
        # a stream of its own: the fork starts where the next layer will, and drawing from
        # that same state would make the mixer's and that layer's initial values related
        torch.manual_seed(int(torch.randint(0, 2 ** 62, (1,))))
        return MIXERS[kind](config)


def mixer_penalty(mixer, config):
    """Explicit regulariser for one mixer (None = nothing): ``mixer_l2`` * sum of
    squared mixer weights (the same knob for every mixer kind), plus the mixer's
    own ``penalty()`` (e.g. the Fourier spectral penalty)."""
    terms = []
    lam = float(config.get("mixer_l2", 0.0) or 0.0)
    if lam:
        params = [p for p in mixer.parameters() if p.requires_grad]
        if params:
            terms.append(lam * sum((p ** 2).sum() for p in params))
    own = mixer.penalty() if hasattr(mixer, "penalty") else None
    if own is not None:
        terms.append(own)
    return sum(terms) if terms else None


# ---------------------------------------------------------------------------
# Compression / expansion around a mixer
# ---------------------------------------------------------------------------
class Compressor(nn.Module):
    """Staged compression D -> D//4 -> n_qubits, then angle scaling.

    ``angle_norm``: "layer" (default) puts a LayerNorm over the n pre-angles, which keeps
    them in tanh's working range but fixes their mean and variance, so the angle vector has
    n - 2 degrees of freedom (6 of 8; at 2 qubits each angle is only a sign, at 1 a constant).
    "none" passes the linear output to tanh directly (all n). Every compressed head, quantum
    or classical, shares the compressor, so comparisons are fair either way.
    """

    def __init__(self, d_model, n_qubits, angle_norm="layer"):
        super().__init__()
        mid = max(d_model // 4, n_qubits)
        if angle_norm == "layer":
            if n_qubits <= 2:
                warnings.warn(f"angle_norm=layer with n_qubits={n_qubits}: a LayerNorm over "
                              f"{n_qubits} value(s) leaves {'no input information' if n_qubits == 1 else 'only the sign of each angle'}; "
                              f"set angle_norm: none", stacklevel=3)
            norm = nn.LayerNorm(n_qubits)
        elif angle_norm == "none":
            norm = nn.Identity()
        else:
            raise ValueError(f"unknown angle_norm '{angle_norm}' (layer | none)")
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, mid),
            nn.GELU(),
            nn.Linear(mid, n_qubits),
            norm,
        )

    def forward(self, x):
        return to_angles(self.net(x))


class BottleneckAdapter(nn.Module):
    """Standard (Houlsby-style) residual adapter D -> D//4 -> D, zero-gated.

    The usual classical choice for parameter-efficient LM adaptation, with about
    the same parameter count as the compress/expand path of CompressedAdapter
    but no squeeze to n_qubits numbers. It plays the role logistic regression plays for
    the classification heads: the baseline a practitioner would actually use.
    """

    def __init__(self, d_model, config):
        super().__init__()
        mid = max(d_model // 4, 1)
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, mid), nn.GELU(),
                                 nn.Linear(mid, d_model))
        self.gate = nn.Parameter(torch.full((d_model,), float(config.get("gate_init", 0.0))))

    def forward(self, x):
        out = self.net(x.to(self.gate.dtype))  # adapter stays fp32 under an fp16/bf16 backbone
        return x + (self.gate * out).to(x.dtype)


class CompressedAdapter(nn.Module):
    """Residual adapter for hidden states [..., D]: compress -> mixer -> expand, gated.

    The gate starts at zero (``gate_init``), so inserting this into a pretrained LLM
    leaves its behaviour unchanged at step 0 (generation included).
    """

    def __init__(self, d_model, config):
        super().__init__()
        self.n_qubits = config.get("n_qubits", 8)
        mid = max(d_model // 4, self.n_qubits)
        self.compress = Compressor(d_model, self.n_qubits, config.get("angle_norm", "layer"))
        self.mixer = build_mixer(config, isolated=True)  # expand: same init for every mixer
        self.expand = nn.Sequential(nn.Linear(self.n_qubits, mid), nn.GELU(), nn.Linear(mid, d_model))
        self.gate = nn.Parameter(torch.full((d_model,), float(config.get("gate_init", 0.0))))
        self.fallback_on_error = config.get("fallback_on_error", False)
        self.fallback_count = 0

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).to(self.gate.dtype)  # [N, D], N = B*T; fp32 under fp16 backbones
        try:
            q = self.mixer(self.compress(flat))
        except Exception as e:  # opt-in, for flaky remote backends (IonQ): skip this adapter
            if not self.fallback_on_error:
                raise
            self.fallback_count += 1
            warnings.warn(f"adapter mixer failed (#{self.fallback_count}), its input is passed through: {e!r}")
            return x
        out = self.expand(q).reshape(shape)
        return x + (self.gate * out).to(x.dtype)
