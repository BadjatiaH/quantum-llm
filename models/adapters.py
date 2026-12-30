"""Causal LMs with residual adapters (quantum or classical) after transformer blocks.

A ``CompressedAdapter`` (or, for ``adapter_type: bottleneck``, a standard
``BottleneckAdapter``) is attached to the output of the last ``adapter_layers``
blocks via forward hooks, so any Hugging Face decoder (GPT-2, SmolLM, Qwen,
Llama, Pythia...) works without editing its source. The circuit runs once per
token: a forward pass evaluates B*T circuits per adapted layer.

Adapters are zero-gated at init, so the model generates exactly like the base
model at step 0 and training only has to learn a useful perturbation.
"""
import torch
from torch import nn

from models.backbone import freeze, hidden_size, load_backbone, seed_trained_part, transformer_blocks
from models.mixers import BottleneckAdapter, CompressedAdapter, mixer_penalty
from models.state import TrainedStateMixin


class AdapterLM(TrainedStateMixin, nn.Module):
    """Frozen causal LM + residual adapters after its last ``adapter_layers`` blocks.

    Config: ``mixer`` (quantum | mlp | linear | fourier | identity) for the
    compress -> mixer -> expand adapter, or ``adapter_type: bottleneck`` for a
    standard adapter without the n_qubits squeeze."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config = config or {}
        self.lm = load_backbone(config, causal=True)
        freeze(self.lm, config.get("unfreeze_last_n", 0))
        d_model = hidden_size(self.lm)
        seed_trained_part(config)  # `restart`: another initialisation of the adapters only

        blocks = transformer_blocks(self.lm)
        n_adapt = config.get("adapter_layers", 1)
        if not 1 <= n_adapt <= len(blocks):
            raise ValueError(f"adapter_layers must be in [1, {len(blocks)}]")
        self.adapted_indices = list(range(len(blocks) - n_adapt, len(blocks)))
        block_cls = BottleneckAdapter if config.get("adapter_type") == "bottleneck" else CompressedAdapter
        self.adapters = nn.ModuleList(block_cls(d_model, config) for _ in self.adapted_indices)

        self._hooks = [
            blocks[i].register_forward_hook(self._make_hook(adapter))
            for i, adapter in zip(self.adapted_indices, self.adapters)
        ]

    @staticmethod
    def _make_hook(adapter):
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                return (adapter(output[0]),) + tuple(output[1:])
            return adapter(output)
        return hook

    def train(self, mode=True):
        """The frozen LM stays in eval mode (no dropout); only the adapters train."""
        super().train(mode)
        if not self.config.get("unfreeze_last_n", 0):
            self.lm.eval()
        return self

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.lm(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    @torch.no_grad()
    def generate(self, *args, **kwargs):
        return self.lm.generate(*args, **kwargs)

    def penalty(self):
        """Sum of the adapters' mixer penalties (mixer_l2, Fourier spectral), or None."""
        terms = [mixer_penalty(a.mixer, self.config) for a in self.adapters if hasattr(a, "mixer")]
        terms = [t for t in terms if t is not None]
        return sum(terms) if terms else None

    def load_trained_state(self, state):
        if state and not any(k.startswith(("adapters.", "lm.")) for k in state):
            state = {f"adapters.{k}": v for k, v in state.items()}  # adapter-only files of earlier versions
        super().load_trained_state(state)

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
