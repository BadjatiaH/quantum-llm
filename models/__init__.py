"""Model registry, same pattern as the segmentation repo's ``MODEL_REGISTRY``."""

from models.adapters import AdapterLM
from models.classifiers import CompressedHeadClassifier, LinearHeadClassifier


def _with(cls, **defaults):
    """Register a class with config defaults (explicit config keys win)."""
    def build(config, **kwargs):
        return cls(config={**defaults, **config}, **kwargs)
    return build


# Classification (frozen encoder + head)
CLASSIFIER_REGISTRY = {
    "linear_head": _with(LinearHeadClassifier),
    "quantum_head": _with(CompressedHeadClassifier, mixer="quantum"),
    "mlp_head": _with(CompressedHeadClassifier, mixer="mlp"),          # param-matched-ish classical
    "linear_mixer_head": _with(CompressedHeadClassifier, mixer="linear"),
    "compress_only_head": _with(CompressedHeadClassifier, mixer="identity"),  # ablation
}

# Causal LM (frozen decoder + per-token residual adapters)
LM_REGISTRY = {
    "quantum_adapter_lm": _with(AdapterLM, mixer="quantum"),
    "mlp_adapter_lm": _with(AdapterLM, mixer="mlp"),
    "compress_only_adapter_lm": _with(AdapterLM, mixer="identity"),
}

MODEL_REGISTRY = {**CLASSIFIER_REGISTRY, **LM_REGISTRY}


def get_model(config):
    name = config["model"]
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")
    if name in CLASSIFIER_REGISTRY:
        return MODEL_REGISTRY[name](config, n_classes=config.get("n_classes", 2))
    return MODEL_REGISTRY[name](config)


def count_parameters(model):
    """Trainable parameter counts, split into quantum and classical."""
    quantum = sum(p.numel() for n, p in model.named_parameters()
                  if p.requires_grad and "mixer.weights" in n)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"trainable": total, "quantum": quantum, "classical": total - quantum}
