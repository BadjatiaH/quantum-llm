"""Loading open-source Hugging Face backbones, pooling, and freezing."""
import hashlib

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer


def _from_random_config(spec, causal):
    """Build a small randomly initialised model offline (used by tests).

    spec example: {"model_type": "gpt2", "n_embd": 64, "n_layer": 2, "n_head": 2, "vocab_size": 128}
    """
    spec = dict(spec)
    cfg = AutoConfig.for_model(spec.pop("model_type"), **spec)
    cls = AutoModelForCausalLM if causal else AutoModel
    return cls.from_config(cfg)


def backbone_dtype(config):
    """``torch_dtype`` from the config (default float32). Always passed explicitly:
    transformers >= 5 otherwise loads a checkpoint in the dtype it was saved in
    (SmolLM2 is saved in bfloat16), so results would depend on the library version."""
    return getattr(torch, config.get("torch_dtype") or "float32")


def load_backbone(config, causal=False):
    """Return a Hugging Face model. Uses ``backbone`` (hub id or local path),
    or ``random_backbone`` (a config dict) for offline tests."""
    if config.get("random_backbone"):
        return _from_random_config(config["random_backbone"], causal).to(backbone_dtype(config))
    import transformers
    from packaging.version import Version
    cls = AutoModelForCausalLM if causal else AutoModel
    key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"  # renamed in 4.56
    return cls.from_pretrained(config["backbone"], **{key: backbone_dtype(config)})


def load_tokenizer(config):
    tok = AutoTokenizer.from_pretrained(config.get("tokenizer") or config["backbone"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Right padding: "last" pooling reads the last real token at mask.sum() - 1, and models
    # with absolute positions see every text start at position 0. Some decoder tokenizers
    # pad on the left by default. (The LM arm never pads: fixed blocks, one prompt.)
    tok.padding_side = "right"
    return tok


def tokenizer_for(config):
    """The backbone's tokenizer, or None for ``synthetic`` data (already token ids)."""
    return None if config.get("synthetic") else load_tokenizer(config)


def hidden_size(model):
    cfg = model.config
    for key in ("hidden_size", "n_embd", "d_model", "dim"):
        if hasattr(cfg, key):
            return getattr(cfg, key)
    raise ValueError("Could not infer hidden size from backbone config")


def seed_trained_part(config):
    """Call after building the frozen backbone, before the trained layers. ``restart: k``
    (k > 0) initialises the trained part (head or adapters) from another random stream at
    the same seed, so tuning over ``restart`` gives a model several initialisations while
    its data, batch order and frozen backbone (even a randomly initialised stand-in, whose
    cached embeddings stay valid) are unchanged. ``restart: 0`` changes nothing."""
    restart = int(config.get("restart", 0) or 0)
    if restart:
        # hashed, not seed * c + restart: that made seed 0's restarts 1 and 2 the default
        # streams of seeds 1 and 2, so their heads started from the same weights
        key = f"restart/{int(config.get('seed', 0))}/{restart}".encode()
        torch.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little") >> 1)


def freeze(model, unfreeze_last_n=0):
    for p in model.parameters():
        p.requires_grad = False
    if unfreeze_last_n:
        for block in transformer_blocks(model)[-unfreeze_last_n:]:
            for p in block.parameters():
                p.requires_grad = True


def transformer_blocks(model):
    """Find the list of transformer blocks across common architectures."""
    candidates = [
        "model.layers",            # Llama, Qwen, Mistral, SmolLM, Gemma
        "layers",                  # bare decoder models
        "transformer.h", "h",      # GPT-2
        "gpt_neox.layers",         # Pythia
        "encoder.layer",           # BERT / MiniLM (AutoModel)
        "model.decoder.layers",    # OPT
    ]
    for path in candidates:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList):
            return list(obj)
    raise ValueError("Could not locate transformer blocks for this architecture")


def pool(hidden, attention_mask, mode="mean"):
    """hidden: [B, T, D], attention_mask: [B, T] -> [B, D]."""
    if mode == "cls":
        return hidden[:, 0]
    if mode == "last":  # for decoder-only models with right padding
        idx = attention_mask.sum(dim=1).clamp(min=1) - 1
        return hidden[torch.arange(hidden.size(0), device=hidden.device), idx]
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
