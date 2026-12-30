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


# ---------------------------------------------------------------------------
# Baselines and diagnostics
# ---------------------------------------------------------------------------
def _outputs(cfg, X, w):
    q, _ = get_circuit(cfg)
    return torch.stack(list(q(X, **w)), -1).double()


@pytest.mark.parametrize("name", list(CIRCUIT_REGISTRY))
def test_tensor_fourier_spans_circuit(name):
    """The fourier_head basis contains every function the circuit can output."""
    from models.quantum_layers import FourierMixer
    cfg = {"circuit": name, "n_qubits": 4, "n_layers": 2}
    _, shapes = get_circuit(cfg)
    torch.manual_seed(0)
    w = {k: torch.rand(s) * 6.28 for k, s in shapes.items()}
    X = (torch.rand(1500, 4) * 2 - 1) * torch.pi
    Y = _outputs(cfg, X, w)
    m = FourierMixer({**cfg, "fourier_mode": "tensor"})
    cos, sin = m._per_qubit(X)
    b = torch.cat([torch.ones_like(cos[..., :1]), cos, sin], -1)
    f = b[:, 0]
    for i in range(1, 4):
        f = (f.unsqueeze(-1) * b[:, i].unsqueeze(1)).flatten(1)
    f = f.double()
    resid = f @ torch.linalg.lstsq(f, Y).solution - Y
    assert resid.abs().max() < 1e-6


@pytest.mark.parametrize("name", list(CIRCUIT_REGISTRY))
def test_no_entangle_outputs_are_independent(name):
    cfg = {"circuit": name, "n_qubits": 4, "n_layers": 2, "entangle": False}
    _, shapes = get_circuit(cfg)
    w = {k: torch.rand(s) * 6.28 for k, s in shapes.items()}
    X = (torch.rand(50, 4) * 2 - 1) * torch.pi
    X2 = X.clone()
    X2[:, 1:] = 0.3
    assert torch.allclose(_outputs(cfg, X, w)[:, 0], _outputs(cfg, X2, w)[:, 0], atol=1e-6)


def test_qufex_one_layer_entanglers_do_not_affect_z_readout():
    """CZ commutes with Z, so a CZ ring right before the measurement is invisible."""
    cfg = {"circuit": "qufex_circuit", "n_qubits": 4, "n_layers": 1}
    _, shapes = get_circuit(cfg)
    w = {k: torch.rand(s) * 6.28 for k, s in shapes.items()}
    X = (torch.rand(50, 4) * 2 - 1) * torch.pi
    assert torch.allclose(_outputs(cfg, X, w), _outputs({**cfg, "entangle": False}, X, w), atol=1e-6)


def test_meyer_wallach_reference_states():
    from scripts.diagnose import meyer_wallach
    product = torch.zeros(1, 4, dtype=torch.complex128)
    product[0, 0] = 1
    bell = torch.zeros(1, 4, dtype=torch.complex128)
    bell[0, 0] = bell[0, 3] = 2 ** -0.5
    assert meyer_wallach(product, 2).item() == pytest.approx(0.0, abs=1e-9)
    assert meyer_wallach(bell, 2).item() == pytest.approx(1.0, abs=1e-9)


def test_sweep_summarize_diagnose_pipeline(tmp_path):
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    py = sys.executable
    csv_path, runs = tmp_path / "s.csv", tmp_path / "runs"
    env = {**os.environ, "PYTHONPATH": root}
    subprocess.run([py, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml",
                    "--set", "epochs=2", f"output_dir={runs}",
                    "--models", "linear_head", "fourier_head", "quantum_noent_head", "quantum_head",
                    "--n-train", "32", "--seeds", "0", "1", "--out", str(csv_path)],
                   cwd=root, env=env, check=True, capture_output=True)
    subprocess.run([py, "scripts/summarize.py", str(csv_path), "--out", str(tmp_path / "sum")],
                   cwd=root, env=env, check=True, capture_output=True)
    assert (tmp_path / "sum.md").exists() and (tmp_path / "sum.png").exists()
    subprocess.run([py, "scripts/diagnose.py", "run", str(runs / "quantum_noent_head_n32_s0.json"),
                    "--out", str(tmp_path / "d.json")],
                   cwd=root, env=env, check=True, capture_output=True)
    import json
    rep = json.load(open(tmp_path / "d.json"))[0]
    assert rep["entangle"] is False
    assert rep["meyer_wallach_trained"]["mean"] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Built-in torch simulator, validation split, tuned sweep
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(CIRCUIT_REGISTRY))
@pytest.mark.parametrize("entangle", [True, False])
def test_torch_sim_matches_pennylane(name, entangle):
    cfg = {"circuit": name, "n_qubits": 4, "n_layers": 2, "entangle": entangle}
    pl, shapes = get_circuit(cfg)
    ts, _ = get_circuit({**cfg, "device": "torch"})
    torch.manual_seed(1)
    w = {k: (torch.rand(s, dtype=torch.float64) * 6.28).requires_grad_() for k, s in shapes.items()}
    X = (torch.rand(9, 4, dtype=torch.float64) * 2 - 1) * torch.pi
    a, b = torch.stack(list(pl(X, **w)), -1), torch.stack(list(ts(X, **w)), -1)
    assert torch.allclose(a, b, atol=1e-10)
    ga = torch.autograd.grad(a.sum(), list(w.values()))
    gb = torch.autograd.grad(b.sum(), list(w.values()))
    assert all(torch.allclose(x, y, atol=1e-10) for x, y in zip(ga, gb))
    sa = get_circuit(cfg, measure="state")[0](X, **w)
    sb = get_circuit({**cfg, "device": "torch"}, measure="state")[0](X, **w)
    assert torch.allclose(sa, sb.to(sa.dtype), atol=1e-10)


def test_disjoint_val_split():
    from data import balanced_subsample, disjoint_val
    labels = [i % 2 for i in range(500)]
    tr = balanced_subsample(labels, 64, seed=3)
    va = disjoint_val(labels, tr, 40, seed=3)
    assert len(va) == 40 and not set(tr) & set(va)
    assert sum(labels[i] for i in va) == 20


def test_mixer_lr_applies_to_every_mixer():
    from utils import param_groups
    for name in ("quantum_head", "mlp_head", "fourier_sep_head"):
        model = get_model({"model": name, "random_backbone": ENC, "n_qubits": 4, "n_layers": 1})
        groups = param_groups(model, 1e-3, 1e-2)
        assert len(groups) == 2 and groups[1]["lr"] == 1e-2
        assert sum(p.numel() for p in groups[1]["params"]) == count_parameters(model)["mixer"] > 0


def test_tuned_sweep_selects_on_val(tmp_path):
    import csv
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": root}
    out, runs = tmp_path / "t.csv", tmp_path / "runs"
    subprocess.run([sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml",
                    "--set", "steps=6", "eval_every=3", "n_val=32", "device=torch", f"output_dir={runs}",
                    "--models", "linear_head", "quantum_head", "--n-train", "32", "--seeds", "0",
                    "--tune", "lr=0.001,0.01", "mixer_lr=0.01,0.1", "--out", str(out)],
                   cwd=root, env=env, check=True, capture_output=True)
    rows = list(csv.DictReader(open(out)))
    trials = list(csv.DictReader(open(tmp_path / "t.trials.csv")))
    assert len(rows) == 2
    assert sum(t["label"] == "linear_head" for t in trials) == 2   # no mixer: mixer_lr axis skipped
    assert sum(t["label"] == "quantum_head" for t in trials) == 4
    for r in rows:
        mine = [t for t in trials if t["label"] == r["label"]]
        assert float(r["val_acc"]) == max(float(t["val_acc"]) for t in mine)
    assert (runs / "quantum_head_n32_s0.pt").exists()
    subprocess.run([sys.executable, "scripts/summarize.py", str(out), "--out", str(tmp_path / "s")],
                   cwd=root, env=env, check=True, capture_output=True)
    assert "best classical" in (tmp_path / "s.md").read_text()


# ---------------------------------------------------------------------------
# RQ1 / RQ2 additions: regularised and parameter-matched surrogates, sklearn
# baselines, Holm correction, Fourier surrogate of a trained circuit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["tensor", "separable", "lowrank", "cp"])
def test_fourier_modes_forward(mode):
    from models.quantum_layers import FourierMixer
    m = FourierMixer({"circuit": "reupload_circuit", "n_qubits": 3, "n_layers": 2, "fourier_mode": mode,
                      "fourier_rank": 2, "fourier_spectral": 0.1})
    out = m((torch.rand(5, 3) * 2 - 1) * torch.pi)
    assert out.shape == (5, 3)
    loss = out.sum() + (m.penalty() if m.penalty() is not None else 0)
    loss.backward()


def test_spectral_degree_matches_features():
    """degree[f] must be the total frequency of tensor feature f (checked on single-angle probes)."""
    from models.quantum_layers import FourierMixer
    m = FourierMixer({"circuit": "reupload_circuit", "n_qubits": 3, "n_layers": 2, "fourier_mode": "tensor"})
    assert m.degree.shape[0] == 5 ** 3 and m.degree[0] == 0 and m.degree.max() == 3 * 2
    # a feature's frequency in qubit q shows up when only angle q varies: compare to its degree
    t = torch.linspace(-torch.pi, torch.pi, 257)[:-1]
    total = torch.zeros(125)
    for q in range(3):
        a = torch.full((256, 3), 0.7)
        a[:, q] = t
        spec = torch.fft.rfft(m.tensor_features(a), dim=0).abs()
        total += (spec > 1e-6 * spec.max()).float().mul(torch.arange(spec.shape[0]).unsqueeze(1)).amax(0)
    assert torch.equal(total, m.degree)


def test_cp_match_has_circuit_param_count():
    from models.quantum_layers import FourierMixer, circuit_param_count
    cfg = {"circuit": "qufex_circuit", "n_qubits": 8, "n_layers": 2, "fourier_mode": "cp", "fourier_rank": "match"}
    m = FourierMixer(cfg)
    assert sum(p.numel() for p in m.parameters()) == circuit_param_count(cfg) == 32


def test_penalties_reach_the_loss():
    model = get_model({"model": "fourier_l2_head", "random_backbone": ENC, "n_qubits": 4, "n_layers": 1})
    assert model.penalty() is not None and model.penalty() > 0
    assert get_model({"model": "fourier_head", "random_backbone": ENC, "n_qubits": 4}).penalty() is None
    assert get_model({"model": "linear_head", "random_backbone": ENC}).penalty() is None


@pytest.mark.parametrize("name", ["logreg_sk", "svc_rbf_sk"])
def test_sklearn_baselines(name):
    from train_classifier import run
    from utils import load_config
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = run(load_config(os.path.join(root, "configs/smoke_test.yaml"),
                          [f"model={name}", "n_val=32", "verbose=false"]))
    assert res["selected"]["C"] in [0.01, 0.1, 1.0, 10.0, 100.0]
    assert res["params"]["mixer"] == 0 and 0 <= res["selected"]["eval_acc"] <= 1


def test_holm():
    from scripts.summarize import holm
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_fourier_surrogate_reproduces_trained_circuit(tmp_path):
    import json
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": root}
    runs = tmp_path / "runs"
    subprocess.run([sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml",
                    "--set", "steps=20", "device=torch", f"output_dir={runs}", "--models", "quantum_head",
                    "--n-train", "32", "--seeds", "0", "--out", str(tmp_path / "s.csv")],
                   cwd=root, env=env, check=True, capture_output=True)
    subprocess.run([sys.executable, "scripts/diagnose.py", "run", str(runs / "quantum_head_n32_s0.json"),
                    "--out", str(tmp_path / "d.json")], cwd=root, env=env, check=True, capture_output=True)
    sur = json.load(open(tmp_path / "d.json"))[0]["fourier_surrogate"]
    assert sur["oracle"]["r2_mean"] > 0.999 and sur["oracle"]["agreement_with_quantum"] > 0.99


# ---------------------------------------------------------------------------
# Generative arm: LM adapters in the research pipeline
# ---------------------------------------------------------------------------
LLAMA = {"model_type": "llama", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
         "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 50}


def test_lm_blocks_low_data_split(tmp_path):
    from data import load_lm_blocks
    path = tmp_path / "corpus.txt"
    path.write_text("".join(chr(97 + i % 26) for i in range(20000)))
    tok = lambda t, **kw: {"input_ids": torch.tensor([[ord(c) for c in t]])}  # noqa: E731
    cfg = {"text_file": str(path), "block_size": 16, "n_train": 10, "n_val": 4, "max_eval_blocks": 5,
           "use_cache": False}
    a, b = load_lm_blocks({**cfg, "seed": 0}, tok), load_lm_blocks({**cfg, "seed": 1}, tok)
    assert a["train"].shape == (10, 16) and a["val"].shape == (4, 16) and a["eval"].shape == (5, 16)
    assert not torch.equal(a["train"], b["train"])          # seeds see different subsets
    assert torch.equal(a["eval"], b["eval"]) and torch.equal(a["val"], b["val"])  # fixed across seeds


@pytest.mark.parametrize("name", list(LM_REGISTRY))
def test_adapter_lm_llama_architecture(name):
    """SmolLM is a Llama-architecture model; every adapter must hook into it and start as identity."""
    model = get_model({"model": name, "random_backbone": LLAMA, "n_qubits": 4, "n_layers": 2,
                       "device": "torch"}).eval()
    ids = torch.randint(0, 50, (2, 6))
    with torch.no_grad():
        with_adapter = model(ids).logits
        model.remove_hooks()
        without = model(ids).logits
    assert torch.equal(with_adapter, without)


def test_lm_sweep_summarize_diagnose(tmp_path):
    import csv
    import json
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": root}
    out, runs = tmp_path / "lm.csv", tmp_path / "runs"
    subprocess.run([sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_lm.yaml",
                    "--set", "steps=10", "eval_every=5", f"output_dir={runs}",
                    "--models", "bottleneck_adapter_lm", "fourier_adapter_lm", "quantum_adapter_lm",
                    "--n-train", "8", "--seeds", "0", "1", "--tune", "mixer_lr=0.003,0.03", "--out", str(out)],
                   cwd=root, env=env, check=True, capture_output=True)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 6 and all(float(r["sel_loss"]) > 0 and r["base_loss"] for r in rows)
    trials = list(csv.DictReader(open(tmp_path / "lm.trials.csv")))
    assert sum(t["label"] == "bottleneck_adapter_lm" for t in trials) == 2  # no mixer: 1 trial per seed
    subprocess.run([sys.executable, "scripts/summarize.py", str(out), "--out", str(tmp_path / "s")],
                   cwd=root, env=env, check=True, capture_output=True)
    md = (tmp_path / "s.md").read_text()
    assert "base model (no adapter)" in md and "RQ1" in md and "eval − train loss" in md
    subprocess.run([sys.executable, "scripts/diagnose.py", "run", str(runs / "quantum_adapter_lm_n8_s0.json"),
                    "--out", str(tmp_path / "d.json")], cwd=root, env=env, check=True, capture_output=True)
    rep = json.load(open(tmp_path / "d.json"))[0]
    sur = rep["adapters"][0]["fourier_surrogate"]
    assert rep["task"] == "lm" and sur["oracle"]["r2_mean"] > 0.999
    assert sur["oracle"]["eval_loss"] == pytest.approx(rep["eval_loss"], abs=1e-4)


# ---------------------------------------------------------------------------
# Regression tests for the audit fixes
# ---------------------------------------------------------------------------
def test_frozen_backbones_stay_in_eval_mode():
    clf = get_model({"model": "quantum_head", "random_backbone": ENC, "n_qubits": 4, "device": "torch"}).train()
    assert not clf.backbone.training and clf.compress.training
    lm = get_model({"model": "quantum_adapter_lm", "random_backbone": DEC, "n_qubits": 4, "device": "torch"}).train()
    assert not lm.lm.training and lm.adapters.training


@pytest.mark.parametrize("name", ["quantum_adapter_lm", "bottleneck_adapter_lm"])
def test_adapters_under_half_precision_backbone(name):
    model = get_model({"model": name, "random_backbone": DEC, "n_qubits": 4, "device": "torch", "gate_init": 0.1})
    model.lm.to(torch.bfloat16)
    ids = torch.randint(0, 50, (2, 6))
    out = model(ids, labels=ids)
    out.loss.backward()
    assert all(p.dtype == torch.float32 for p in model.adapters.parameters())
    assert model.adapters[0].gate.grad is not None


def test_finite_shots_still_trainable():
    import warnings
    qnode, shapes = get_circuit({"circuit": "qbnet_circuit", "n_qubits": 3, "n_layers": 1, "shots": 500})
    w = {k: torch.rand(s, requires_grad=True) for k, s in shapes.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out = torch.stack(list(qnode(torch.rand(4, 3), **w)), -1)
    out.sum().backward()
    assert w["weights"].grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# The real loading path (AutoTokenizer, from_pretrained, load_dataset), offline
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def hf_assets(tmp_path_factory):
    """Local stand-ins for the hub: a BPE tokenizer, tiny BERT / Llama checkpoints
    saved with save_pretrained, and SST-2 / WikiText-shaped parquet datasets."""
    from datasets import Dataset
    from tokenizers import Tokenizer, decoders, pre_tokenizers, processors, trainers
    from tokenizers import models as tok_models
    from transformers import BertConfig, BertModel, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("hf")
    pos, neg, neu = "good great fine".split(), "bad dull awful".split(), "the a film plot was it".split()
    sents = {}
    for split, n in (("train", 120), ("validation", 40)):
        labels = [i % 2 for i in range(n)]
        sents[split] = [" ".join([neu[(i * 7 + j) % 6] for j in range(5)] + [(pos if y else neg)[i % 3]])
                        for i, y in enumerate(labels)]
        os.makedirs(root / "sst2", exist_ok=True)
        Dataset.from_dict({"sentence": sents[split], "label": labels}).to_parquet(
            str(root / "sst2" / f"{split}-00000-of-00001.parquet"))
    lines = [" ".join(neu[(i + j) % 6] for j in range(12)) + " .\n" for i in range(300)]
    os.makedirs(root / "wiki", exist_ok=True)
    for split in ("train", "validation", "test"):
        Dataset.from_dict({"text": lines}).to_parquet(str(root / "wiki" / f"{split}-00000-of-00001.parquet"))

    def bpe(special):
        t = Tokenizer(tok_models.BPE(unk_token=special[0]))
        t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
        t.train_from_iterator(sents["train"] + lines, trainers.BpeTrainer(
            vocab_size=300, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        return t

    t = bpe(["[UNK]", "[PAD]", "[CLS]", "[SEP]"])
    t.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", t.token_to_id("[CLS]")), ("[SEP]", t.token_to_id("[SEP]"))])
    enc = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                  sep_token="[SEP]")
    dec = PreTrainedTokenizerFast(tokenizer_object=bpe(["<|endoftext|>"]), bos_token="<|endoftext|>",
                                  eos_token="<|endoftext|>")  # no pad token, like SmolLM2
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=len(enc), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=64)).save_pretrained(root / "bert")
    enc.save_pretrained(root / "bert")
    # saved in bfloat16, like SmolLM2: loading must still give float32 unless torch_dtype says otherwise
    LlamaForCausalLM(LlamaConfig(vocab_size=len(dec), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                 num_attention_heads=4, num_key_value_heads=2, bos_token_id=dec.bos_token_id,
                                 eos_token_id=dec.eos_token_id)).to(torch.bfloat16).save_pretrained(root / "llama")
    dec.save_pretrained(root / "llama")
    return {k: str(root / k) for k in ("sst2", "wiki", "bert", "llama")}


def test_real_classification_path(hf_assets, tmp_path):
    from train_classifier import run
    cfg = {"backbone": hf_assets["bert"], "dataset": {"name": hf_assets["sst2"]}, "max_length": 16,
           "model": "quantum_head", "n_qubits": 4, "device": "torch", "n_train": 32, "n_val": 16,
           "steps": 6, "eval_every": 3, "cache_dir": str(tmp_path / "emb"), "verbose": False}
    res = run(dict(cfg))
    assert res["selected"] is not None and len(res["history"]) == 2
    sk = run({**cfg, "model": "logreg_sk"})  # reuses the cached embeddings
    assert 0.0 <= sk["final"]["eval_acc"] <= 1.0 and len(os.listdir(tmp_path / "emb")) == 3


def test_real_lm_path(hf_assets, tmp_path):
    import math
    from models.backbone import load_backbone
    from train_lm import run
    assert next(load_backbone({"backbone": hf_assets["llama"]}, causal=True).parameters()).dtype == torch.float32
    cfg = {"backbone": hf_assets["llama"], "dataset": {"name": hf_assets["wiki"], "subset": None},
           "model": "quantum_adapter_lm", "n_qubits": 4, "device": "torch", "block_size": 16, "n_train": 4,
           "n_val": 2, "max_eval_blocks": 2, "steps": 4, "eval_every": 2, "batch_size": 2,
           "token_cache_dir": str(tmp_path / "tok"), "prompt": "the film", "max_new_tokens": 3, "verbose": False}
    res = run(dict(cfg))
    assert math.isfinite(res["selected"]["eval_loss"]) and "the film" in res["sample"]
    assert run(dict(cfg))["base"] == res["base"]  # second run reads the token cache


def _summarize(tmp_path, rows):
    """Write rows as a sweep CSV and return summarize.py's markdown."""
    import csv
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = tmp_path / "rows.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    subprocess.run([sys.executable, "scripts/summarize.py", str(path), "--out", str(tmp_path / "sum")],
                   cwd=root, check=True, capture_output=True)
    return open(tmp_path / "sum.md").read()


def _table(md, title):
    """Data rows of the markdown table under the heading that starts with ``title``."""
    part = md.split(f"## {title}")[1].split("\n## ")[0]
    return [line for line in part.splitlines() if line.startswith("| `")]


def test_summarize_opponent_missing_at_some_n(tmp_path):
    # LM scores are -loss (about -3): a classical model with no runs at n=32 must not win the selection
    rows = []
    for n in (8, 32):
        for s in range(3):
            for lab, loss in (("quantum_adapter_lm", 3.0), ("bottleneck_adapter_lm", 3.05), ("fourier_adapter_lm", 2.9)):
                if lab == "fourier_adapter_lm" and n == 32:
                    continue
                v = loss + 0.01 * s
                rows.append({"label": lab, "n_train": n, "seed": s, "trainable": 10, "quantum": 32 * ("quantum" in lab),
                             "mixer": 32, "sel_loss": v, "val_loss": v, "sel_train_loss": v - 0.1, "base_loss": 3.2})
    (row,) = _table(_summarize(tmp_path, rows), "Headline")
    assert "[`fourier_adapter_lm`]" in row.split("|")[2] and "[`bottleneck_adapter_lm`]" in row.split("|")[3]


def test_summarize_matches_surrogate_function_class(tmp_path):
    rows = []
    for s in range(3):
        for lab, nq, deg, q, acc in (("quantum_head", 8, 1, 32, 0.70), ("quantum_head@n_qubits=4", 4, 1, 16, 0.65),
                                     ("quantum_head@circuit=reupload_circuit", 8, 2, 48, 0.66),
                                     ("fourier_head", 8, 1, 0, 0.60), ("fourier_head@n_qubits=4", 4, 1, 0, 0.68)):
            rows.append({"label": lab, "n_train": 32, "seed": s, "trainable": 100, "quantum": q, "mixer": 50,
                         "n_qubits": nq, "degree": deg, "sel_acc": acc + 0.01 * s, "val_acc": acc,
                         "sel_train_acc": 0.9})
    rq1 = dict(r.split(" | ", 1) for r in _table(_summarize(tmp_path, rows), "RQ1"))
    assert "[`fourier_head`]" in rq1["| `quantum_head`"]                       # not the 4-qubit one, though it scores higher
    assert "[`fourier_head@n_qubits=4`]" in rq1["| `quantum_head@n_qubits=4`"]
    assert rq1["| `quantum_head@circuit=reupload_circuit`"].startswith("–")     # degree 2: no surrogate in the CSV
