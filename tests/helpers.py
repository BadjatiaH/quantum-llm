"""Shared by the tests: tiny randomly initialised backbones (built from a config, offline)
and a circuit's outputs as one tensor."""
import torch

from circuits import get_circuit

ENC = {"model_type": "bert", "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
       "intermediate_size": 64, "vocab_size": 50}
DEC = {"model_type": "gpt2", "n_embd": 32, "n_layer": 2, "n_head": 2, "vocab_size": 50,
       "bos_token_id": 0, "eos_token_id": 0}
LLAMA = {"model_type": "llama", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
         "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 50}


def circuit_outputs(cfg, X, w):
    """<Z_i> of every qubit for inputs X [N, n] and weights w, as a float64 tensor [N, n]."""
    q, _ = get_circuit(cfg)
    return torch.stack(list(q(X, **w)), -1).double()
