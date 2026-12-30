"""Frozen-LLM classifiers with a classical or quantum head.

This is the IonQ "Quantum LLM Fine-Tuning" setup: a frozen pretrained encoder
produces a sentence embedding and the classification head is replaced by a
parameterised quantum circuit.

    LinearHeadClassifier     embedding -> Linear                     (standard baseline)
    CompressedHeadClassifier embedding -> compress -> mixer -> Linear (quantum or ablation)

The model is split into ``encode`` (frozen, cacheable) and ``head`` (trainable)
so training can precompute embeddings once and train the head quickly.
"""
import torch
from torch import nn

from models.backbone import freeze, hidden_size, load_backbone, pool, seed_trained_part
from models.quantum_layers import Compressor, build_mixer, mixer_penalty
from models.state import TrainedStateMixin


class _FrozenEncoderClassifier(TrainedStateMixin, nn.Module):
    frozen_prefix = "backbone."

    def __init__(self, n_classes, config):
        super().__init__()
        self.config = config
        self.n_classes = n_classes
        self.backbone = load_backbone(config, causal=False)
        self.unfreeze_last_n = config.get("unfreeze_last_n", 0)
        freeze(self.backbone, self.unfreeze_last_n)
        self.pooling = config.get("pooling", "mean")
        self.d_model = hidden_size(self.backbone)
        seed_trained_part(config)  # `restart`: another initialisation of the head only

    @property
    def backbone_frozen(self):
        return self.unfreeze_last_n == 0

    def train(self, mode=True):
        """A frozen backbone stays in eval mode (no dropout), so training sees the
        same features as evaluation and as the embedding cache."""
        super().train(mode)
        if self.backbone_frozen:
            self.backbone.eval()
        return self

    def encode(self, input_ids, attention_mask):
        """Pooled sentence embedding, always float32: the head is float32 whatever the
        backbone's ``torch_dtype`` (half precision only saves backbone memory)."""
        with torch.set_grad_enabled(not self.backbone_frozen and torch.is_grad_enabled()):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return pool(out.last_hidden_state, attention_mask, self.pooling).float()

    def head(self, features):
        raise NotImplementedError

    def penalty(self):
        """Explicit regulariser added to the training loss (see mixer_penalty)."""
        mixer = getattr(self, "mixer", None)
        return None if mixer is None else mixer_penalty(mixer, self.config)

    def forward(self, input_ids, attention_mask):
        return self.head(self.encode(input_ids, attention_mask))


class LinearHeadClassifier(_FrozenEncoderClassifier):
    def __init__(self, n_classes, config=None):
        super().__init__(n_classes, config or {})
        self.dropout = nn.Dropout(self.config.get("dropout", 0.1))
        self.fc = nn.Linear(self.d_model, n_classes)

    def head(self, features):
        return self.fc(self.dropout(features))


class CompressedHeadClassifier(_FrozenEncoderClassifier):
    """Set ``mixer`` in the config: quantum | fourier | mlp | linear | identity."""

    def __init__(self, n_classes, config=None):
        super().__init__(n_classes, config or {})
        n_qubits = self.config.get("n_qubits", 8)
        self.dropout = nn.Dropout(self.config.get("dropout", 0.1))
        self.compress = Compressor(self.d_model, n_qubits, self.config.get("angle_norm", "layer"))
        self.mixer = build_mixer(self.config, isolated=True)
        self.fc = nn.Linear(n_qubits, n_classes)  # same init for every mixer at a seed

    def head(self, features):
        return self.fc(self.mixer(self.compress(self.dropout(features))))
