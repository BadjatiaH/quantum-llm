"""Saving and restoring exactly what training changed.

A run's checkpoint holds the trainable part of the model (head or adapters, plus
any backbone blocks unfrozen with ``unfreeze_last_n``). The frozen backbone is
rebuilt from its pretrained checkpoint instead of being saved with every run.
"""


class TrainedStateMixin:
    frozen_prefix = ""  # state-dict prefix of the backbone, e.g. "backbone." or "lm."

    def _trainable_names(self):
        return {n for n, p in self.named_parameters() if p.requires_grad}

    def trained_state(self):
        """Trainable parameters and the buffers of the non-backbone modules, on CPU."""
        trainable = self._trainable_names()
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()
                if not k.startswith(self.frozen_prefix) or k in trainable}

    def load_trained_state(self, state):
        """Inverse of ``trained_state``; refuses a checkpoint that lacks a trained weight."""
        missing, unexpected = self.load_state_dict(state, strict=False)
        trainable = self._trainable_names()
        missing = [k for k in missing if not k.startswith(self.frozen_prefix) or k in trainable]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint does not match the model: missing={missing} unexpected={unexpected}")
