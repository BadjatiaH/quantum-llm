"""Offline tests: tiny randomly initialised backbones, no downloads."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits import CIRCUIT_REGISTRY, get_circuit  # noqa: E402
from models import CLASSIFIER_REGISTRY, LM_REGISTRY, count_parameters, get_model  # noqa: E402

ENC = {"model_type": "bert", "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
       "intermediate_size": 64, "vocab_size": 50}
DEC = {"model_type": "gpt2", "n_embd": 32, "n_layer": 2, "n_head": 2, "vocab_size": 50,
       "bos_token_id": 0, "eos_token_id": 0}


@pytest.mark.parametrize("name", list(CIRCUIT_REGISTRY))
def test_circuit_batched_output(name):
    qnode, shapes = get_circuit({"circuit": name, "n_qubits": 4, "n_layers": 2})
    weights = {k: torch.zeros(s) for k, s in shapes.items()}
    out = qnode(torch.rand(5, 4), **weights)
    out = torch.stack(list(out), dim=-1)
    assert out.shape == (5, 4)
    assert out.abs().max() <= 1.0 + 1e-6


@pytest.mark.parametrize("name", list(CLASSIFIER_REGISTRY))
def test_classifier_forward_backward(name):
    model = get_model({"model": name, "random_backbone": ENC, "n_qubits": 4, "n_layers": 1})
    ids = torch.randint(0, 50, (3, 8))
    logits = model(ids, torch.ones_like(ids))
    assert logits.shape == (3, 2)
    logits.sum().backward()
    assert all(p.grad is None for p in model.backbone.parameters())  # backbone frozen
    if name == "quantum_head":
        assert count_parameters(model)["quantum"] > 0
        assert all(p.grad is not None for p in model.mixer.weights.values())


@pytest.mark.parametrize("name", list(LM_REGISTRY))
def test_adapter_lm(name):
    model = get_model({"model": name, "random_backbone": DEC, "n_qubits": 4, "adapter_layers": 2,
                       "gate_init": 0.1})
    ids = torch.randint(0, 50, (2, 6))
    out = model(ids, labels=ids)
    out.loss.backward()
    assert all(a.gate.grad is not None for a in model.adapters)
    assert model.generate(ids[:, :3], max_new_tokens=3, do_sample=False, pad_token_id=0).shape == (2, 6)


def test_zero_gate_is_identity():
    model = get_model({"model": "quantum_adapter_lm", "random_backbone": DEC, "n_qubits": 4}).eval()
    ids = torch.randint(0, 50, (2, 6))
    with torch.no_grad():
        with_adapter = model(ids).logits
        model.remove_hooks()
        without = model(ids).logits
    assert torch.equal(with_adapter, without)


def test_smoke_training_runs():
    from train_classifier import run
    from utils import load_config
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_config(os.path.join(root, "configs/smoke_test.yaml"), ["epochs=2", "verbose=false"])
    res = run(cfg)
    assert 0.0 <= res["final"]["eval_acc"] <= 1.0
