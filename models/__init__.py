"""Model registry: every model name the configs and the sweep accept.

A name is a model class plus the config keys that define it (``fourier_head`` is a
compressed head with ``mixer: fourier, fourier_mode: tensor``); ``get_model(config)``
builds ``config["model"]`` with those defaults, the config's own keys winning.
Classification heads are ``*_head`` (frozen encoder + head, models/classifiers.py),
LM adapters ``*_adapter_lm`` (frozen decoder + adapters, models/adapters.py); the
scikit-learn baselines ``*_sk`` are fitted by train_classifier.run_sklearn.
"""
import warnings

from models.adapters import AdapterLM
from models.classifiers import CompressedHeadClassifier, LinearHeadClassifier

# Keys that make a registry model what it is: a config that sets one of them differently
# (e.g. ``entangle: true`` in a base config) silently turns quantum_noent_head into
# quantum_head, or fourier_head into a quantum head, so it is warned about.
IDENTITY_KEYS = ("mixer", "fourier_mode", "adapter_type", "entangle")


def _with(cls, **defaults):
    """Register a class with config defaults (explicit config keys win)."""
    def build(config, **kwargs):
        return cls(config={**defaults, **config}, **kwargs)
    build.defaults, build.cls = defaults, cls
    return build


# Classification (frozen encoder + head)
CLASSIFIER_REGISTRY = {
    "linear_head": _with(LinearHeadClassifier),
    "quantum_head": _with(CompressedHeadClassifier, mixer="quantum"),
    # Same circuit with every two-qubit gate removed (product state): is entanglement doing anything?
    "quantum_noent_head": _with(CompressedHeadClassifier, mixer="quantum", entangle=False),
    # Classical baselines for the mixer, all with the same compressor and output layer
    "mlp_head": _with(CompressedHeadClassifier, mixer="mlp"),
    "mlp_matched_head": _with(CompressedHeadClassifier, mixer="mlp", mixer_hidden="match"),
    "linear_mixer_head": _with(CompressedHeadClassifier, mixer="linear"),
    # Exactly the circuit's function class (all Fourier terms), without quantum constraints
    "fourier_head": _with(CompressedHeadClassifier, mixer="fourier", fourier_mode="tensor"),
    # Same frequencies with no cross-qubit terms
    "fourier_sep_head": _with(CompressedHeadClassifier, mixer="fourier", fourier_mode="separable"),
    "compress_only_head": _with(CompressedHeadClassifier, mixer="identity"),  # ablation
    # RQ2: is a low-data quantum advantage just regularisation / few parameters?
    # Same function class as fourier_head, but regularised or parameter-limited.
    "fourier_l2_head": _with(CompressedHeadClassifier, mixer="fourier", fourier_mode="tensor", mixer_l2=1e-3),
    "fourier_spectral_head": _with(CompressedHeadClassifier, mixer="fourier", fourier_mode="tensor",
                                   fourier_spectral=1e-3),
    "fourier_lowrank_head": _with(CompressedHeadClassifier, mixer="fourier", fourier_mode="lowrank",
                                  fourier_rank=2),
    # CP-factorised Fourier model with about as many parameters as the circuit
    "fourier_cp_head": _with(CompressedHeadClassifier, mixer="fourier", fourier_mode="cp", fourier_rank="match"),
}

# Classical baselines used in the industry papers (IonQ: logistic regression, SVC),
# fitted with scikit-learn on the full frozen embedding; C is chosen on the
# validation split. Not nn.Modules: train_classifier.run_sklearn handles them.
SKLEARN_MODELS = {
    "logreg_sk": "logistic regression on the full embedding",
    "svc_rbf_sk": "RBF-kernel SVC on the full embedding",
}

# Causal LM (frozen decoder + per-token residual adapters)
# Mirrors the classification heads one to one, so RQ1/RQ2 can be asked per token.
LM_REGISTRY = {
    "quantum_adapter_lm": _with(AdapterLM, mixer="quantum"),
    "quantum_noent_adapter_lm": _with(AdapterLM, mixer="quantum", entangle=False),
    # Standard Houlsby adapter (no n_qubits squeeze): the practitioner's baseline
    "bottleneck_adapter_lm": _with(AdapterLM, adapter_type="bottleneck"),
    "mlp_adapter_lm": _with(AdapterLM, mixer="mlp"),
    "mlp_matched_adapter_lm": _with(AdapterLM, mixer="mlp", mixer_hidden="match"),
    "fourier_adapter_lm": _with(AdapterLM, mixer="fourier", fourier_mode="tensor"),
    "fourier_sep_adapter_lm": _with(AdapterLM, mixer="fourier", fourier_mode="separable"),
    "compress_only_adapter_lm": _with(AdapterLM, mixer="identity"),
    "linear_mixer_adapter_lm": _with(AdapterLM, mixer="linear"),
    # RQ2
    "fourier_l2_adapter_lm": _with(AdapterLM, mixer="fourier", fourier_mode="tensor", mixer_l2=1e-3),
    "fourier_spectral_adapter_lm": _with(AdapterLM, mixer="fourier", fourier_mode="tensor", fourier_spectral=1e-3),
    "fourier_lowrank_adapter_lm": _with(AdapterLM, mixer="fourier", fourier_mode="lowrank", fourier_rank=2),
    "fourier_cp_adapter_lm": _with(AdapterLM, mixer="fourier", fourier_mode="cp", fourier_rank="match"),
}

MODEL_REGISTRY = {**CLASSIFIER_REGISTRY, **LM_REGISTRY}


def model_name(config):
    """config['model'], with a clear error when it is missing (the study configs leave it
    out because the sweep sets it)."""
    name = config.get("model")
    if not name:
        raise ValueError("no model given: set `model:` in the config or pass --set model=<name> "
                         f"(one of {list(MODEL_REGISTRY) + sorted(SKLEARN_MODELS)})")
    return name


def get_model(config):
    name = model_name(config)
    if name in SKLEARN_MODELS:
        raise ValueError(f"'{name}' is a scikit-learn baseline: use train_classifier.run")
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")
    defaults = MODEL_REGISTRY[name].defaults
    for k in IDENTITY_KEYS:
        if k in defaults and k in config and config[k] != defaults[k]:
            warnings.warn(f"{name}: the config sets {k}={config[k]!r}, overriding the model's own "
                          f"{k}={defaults[k]!r}; it is no longer the model its name says", stacklevel=2)
    if name in CLASSIFIER_REGISTRY:
        return MODEL_REGISTRY[name](config, n_classes=config.get("n_classes", 2))
    return MODEL_REGISTRY[name](config)


def count_parameters(model):
    """Trainable parameter counts: total, quantum (circuit weights), classical, mixer (the
    part that differs between compared heads, quantum or not) and quantum_effective."""
    from models.mixers import QuantumMixer
    trainable = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    total = sum(k for _, k in trainable)
    quantum = sum(p.numel() for m in model.modules() if isinstance(m, QuantumMixer)
                  for p in m.parameters() if p.requires_grad)
    mixer = sum(k for n, k in trainable if ".mixer." in f".{n}")
    # circuit weights the outputs depend on (the rest are last-layer Z rotations that commute
    # with the readout; see circuits.param_counts)
    effective = sum(m.n_effective for m in model.modules()
                    if hasattr(m, "n_effective") and any(p.requires_grad for p in m.parameters()))
    return {"trainable": total, "quantum": quantum, "classical": total - quantum, "mixer": mixer,
            "quantum_effective": effective}
