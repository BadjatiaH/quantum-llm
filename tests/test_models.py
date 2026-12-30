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
    torch.manual_seed(0)
    model = get_model({"model": name, "random_backbone": DEC, "n_qubits": 4, "adapter_layers": 2,
                       "gate_init": 0.1})
    ids = torch.randint(0, 50, (2, 6))
    out = model(ids, labels=ids)
    out.loss.backward()
    assert all(a.gate.grad is not None for a in model.adapters)
    # min_new_tokens: DEC's eos is token 0, which a random model emits now and then (~0.3% of
    # draws end both rows early), so without it the length check was flaky
    out = model.generate(ids[:, :3], max_new_tokens=3, min_new_tokens=3, do_sample=False, pad_token_id=0)
    assert out.shape == (2, 6)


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
    subprocess.run([py, "scripts/diagnose.py", "run", str(runs / "fourier_head_n32_s0.json"),  # skipped
                    str(runs / "quantum_noent_head_n32_s0.json"), "--out", str(tmp_path / "d.json")],
                   cwd=root, env=env, check=True, capture_output=True)
    import json
    reps = json.load(open(tmp_path / "d.json"))
    assert len(reps) == 1
    rep = reps[0]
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


@pytest.mark.parametrize("name", list(CIRCUIT_REGISTRY))
@pytest.mark.parametrize("entangle", [True, False])
def test_fast_torch_sim_matches_generic_path(name, entangle):
    """The fused fast path vs the gate-by-gate path: states, <Z> and all gradients."""
    from circuits.torch_sim import TorchQNode, compile_plan
    n, L = 4, 3
    ops, shapes = CIRCUIT_REGISTRY[name](n, L, entangle=entangle)
    assert compile_plan(ops, n, shapes) is not None                 # every library circuit is planned
    torch.manual_seed(0)
    x0 = (torch.rand(6, n, dtype=torch.float64) * 2 - 1) * torch.pi
    w0 = {k: torch.rand(s, dtype=torch.float64) * 6 for k, s in shapes.items()}
    res = []
    for fast in (True, False):
        x, w = x0.clone().requires_grad_(), {k: v.clone().requires_grad_() for k, v in w0.items()}
        state = TorchQNode(ops, n, measure="state", fast=fast)(x, **w)
        z = torch.stack(TorchQNode(ops, n, fast=fast)(x, **w), -1)
        (z * torch.arange(1, n + 1) + state.abs().sum()).sum().backward()
        res.append([state.detach(), z.detach(), x.grad] + [w[k].grad for k in sorted(w)])
    for a, b in zip(*res):
        assert torch.allclose(a, b, atol=1e-10)
    single = TorchQNode(ops, n)(x0[0], **w0)                          # unbatched input
    assert torch.allclose(torch.stack(single), res[0][1][0], atol=1e-10)


def test_fast_gate_matrices_match_pennylane():
    import pennylane as qml
    from circuits.torch_sim import FAST_GATES, _gate_2x2
    torch.manual_seed(0)
    for name in FAST_GATES:
        gate = getattr(qml, name)
        p = [torch.rand(5, dtype=torch.float64) * 6 - 3 for _ in range(gate.num_params)]
        ours = _gate_2x2(name, p)
        for i in range(5):
            assert torch.allclose(ours[i], torch.as_tensor(qml.matrix(gate(*[t[i] for t in p], wires=0))), atol=1e-12)


def test_unplannable_circuit_falls_back_exactly():
    """An angle computed from the input (2x) cannot be planned; the generic path takes over."""
    import pennylane as qml
    from circuits.torch_sim import TorchQNode, compile_plan

    def ops(inputs, weights):
        for i in range(3):
            qml.RY(2 * inputs[..., i], wires=i)
            qml.RX(weights[i], wires=i)
        qml.CNOT(wires=[0, 1])
        qml.CRZ(weights[3], wires=[1, 2])  # parametrised two-qubit gate

    shapes = {"weights": (4,)}
    assert compile_plan(ops, 3, shapes) is None
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev, interface="torch")
    def ref(inputs, weights):
        ops(inputs, weights)
        return tuple(qml.expval(qml.PauliZ(i)) for i in range(3))
    x, w = torch.rand(4, 3, dtype=torch.float64), torch.rand(4, dtype=torch.float64)
    assert torch.allclose(torch.stack(TorchQNode(ops, 3)(x, weights=w)), torch.stack(ref(x, w)), atol=1e-10)


@pytest.mark.parametrize("combined", [False, True])
def test_fast_torch_sim_plans_around_gates_it_has_no_formula_for(combined):
    """A parametrised two-qubit gate, a constant non-monomial two-qubit gate and a one-qubit
    gate without a formula, inside a planned circuit; with ``combined``, an angle made of
    two weights (w0 - w1), which must not be planned as a constant."""
    import pennylane as qml
    from circuits.torch_sim import TorchQNode, compile_plan

    def ops(inputs, weights):
        qml.RY(inputs[..., 0], wires=0)  # one group, three kinds of source
        qml.RY(weights[4], wires=1)
        qml.RY(inputs[..., 2], wires=2)
        qml.RZ(weights[0] - weights[1] if combined else weights[0], wires=0)
        qml.CRZ(weights[2], wires=[0, 1])
        qml.ECR(wires=[1, 2])
        qml.U2(inputs[..., 0], weights[3], wires=2)
        qml.SWAP(wires=[0, 2])
        qml.CNOT(wires=[2, 1])
        qml.S(wires=1)
        for i in range(3):  # constant angles, different per wire
            qml.RX(0.3 * (i + 1), wires=i)
        qml.CZ(wires=[0, 1])

    plan = compile_plan(ops, 3, {"weights": (5,)})
    if combined:
        assert plan is None
    else:
        assert plan is not None and {st[0] for st in plan.steps} == {"u1s", "mono", "op"}
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev, interface="torch")
    def ref(inputs, weights):
        ops(inputs, weights)
        return tuple(qml.expval(qml.PauliZ(i)) for i in range(3))
    torch.manual_seed(0)
    x0, w0 = torch.rand(5, 3, dtype=torch.float64) * 3, torch.rand(5, dtype=torch.float64) * 3
    res = []
    for qn in (TorchQNode(ops, 3), ref):
        x, w = x0.clone().requires_grad_(), w0.clone().requires_grad_()
        out = torch.stack(qn(x, weights=w), -1)
        (out * torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)).sum().backward()
        res.append((out.detach(), x.grad, w.grad))
    for a, b in zip(*res):
        assert torch.allclose(a, b, atol=1e-10)


def test_every_model_sees_the_same_batch_order():
    """Paired comparisons: at a (size, seed) the batch order must not depend on how much
    randomness the model's initialisation used."""
    import train_classifier
    from utils import load_config
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    seen = {}
    real = torch.utils.data.DataLoader

    def spy(ds, *a, **k):
        loader = real(ds, *a, **k)
        if k.get("shuffle"):
            seen.setdefault(name, [batch[-1].tolist() for batch in loader])
        return loader
    train_classifier.DataLoader = spy
    try:
        for name, extra in (("linear_head", []), ("quantum_head", []), ("fourier_head", []),
                            ("restarted", ["model=quantum_head", "restart=2"])):
            cfg = load_config(os.path.join(root, "configs/smoke_test.yaml"),
                              ["epochs=1", "verbose=false", f"model={name}"] + extra)
            train_classifier.run(cfg)
    finally:
        train_classifier.DataLoader = real
    assert seen["linear_head"] == seen["quantum_head"] == seen["fourier_head"] == seen["restarted"]


def test_models_compared_at_a_seed_differ_only_in_the_mixer_at_init():
    from utils import set_seed
    heads, adapters = {}, {}
    for name in ("quantum_head", "fourier_head", "mlp_head", "compress_only_head"):
        set_seed(0)
        heads[name] = get_model({"model": name, "random_backbone": ENC, "n_qubits": 4})
    for name in ("quantum_adapter_lm", "fourier_adapter_lm", "mlp_adapter_lm"):
        set_seed(0)
        adapters[name] = get_model({"model": name, "random_backbone": DEC, "n_qubits": 4, "adapter_layers": 2})
    ref = heads.pop("quantum_head")
    for m in heads.values():
        assert all(torch.equal(a, b) for a, b in zip(m.compress.state_dict().values(), ref.compress.state_dict().values()))
        assert torch.equal(m.fc.weight, ref.fc.weight) and torch.equal(m.fc.bias, ref.fc.bias)
    ref = adapters.pop("quantum_adapter_lm")
    for m in adapters.values():
        for a, b in zip(m.adapters, ref.adapters):
            assert all(torch.equal(x, y) for x, y in zip(a.expand.state_dict().values(), b.expand.state_dict().values()))
            assert all(torch.equal(x, y) for x, y in zip(a.compress.state_dict().values(), b.compress.state_dict().values()))


def test_lm_base_loss_is_the_frozen_model_whatever_gate_init():
    import train_lm
    from utils import load_config
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = {}
    for g in (0.0, 0.5):
        cfg = load_config(os.path.join(root, "configs/smoke_lm.yaml"),
                          ["steps=1", "verbose=false", f"gate_init={g}", "model=mlp_adapter_lm"])
        res[g] = train_lm.run(cfg)
    assert res[0.5]["base"] == res[0.0]["base"]
    # the gates were restored: training started from gate_init, so step 1 differs from base
    assert res[0.5]["history"][0]["eval_loss"] != pytest.approx(res[0.5]["base"]["eval_loss"], abs=1e-4)


@pytest.mark.parametrize("single,study", [("sst2_quantum_head.yaml", "poc_sst2.yaml"),
                                          ("smollm_quantum_adapter.yaml", "poc_lm.yaml")])
def test_single_run_configs_follow_the_study_protocol(single, study):
    """The single-run configs say they use the study's protocol; a drifted lr or eval size
    would make a one-off run disagree with the sweep's numbers."""
    from utils import load_config
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
    a, b = load_config(os.path.join(root, single)), load_config(os.path.join(root, study))
    free = {"model", "n_train", "seed", "shots", "output_dir", "cache_dir", "encode_batch_size",
            "prompt", "max_new_tokens", "dataset"}  # per-run choices, or set by the sweep
    differ = {k: (a[k], b[k]) for k in set(a) & set(b) - free if a[k] != b[k]}
    assert not differ, differ
    da, db = a["dataset"], b["dataset"]
    assert all(da[k] == db[k] for k in set(da) & set(db)), (da, db)


def test_tokenizer_pads_on_the_right_for_last_token_pooling(tmp_path):
    from tokenizers import Tokenizer, models as tk_models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from models.backbone import load_tokenizer, pool
    tk = Tokenizer(tk_models.WordLevel({"<pad>": 0, "<unk>": 1, "good": 2, "film": 3}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>",
                            padding_side="left").save_pretrained(tmp_path)
    tok = load_tokenizer({"backbone": str(tmp_path)})
    enc = tok(["good film", "film"], padding="max_length", max_length=4, return_tensors="pt")
    assert enc["input_ids"].tolist() == [[2, 3, 0, 0], [3, 0, 0, 0]]
    hidden = enc["input_ids"].unsqueeze(-1).float()  # "hidden state" = token id, to read the pick
    assert pool(hidden, enc["attention_mask"], "last").squeeze(-1).tolist() == [3.0, 3.0]


def test_restart_reinitialises_only_the_trained_part():
    from utils import set_seed

    def build(name, backbone, **kw):
        set_seed(3)
        return get_model({"model": name, "random_backbone": backbone, "n_qubits": 4, "seed": 3, **kw})

    def same(a, b):
        return all(torch.equal(x, y) for x, y in zip(a.values(), b.values()))
    plain, r0, r1 = (build("mlp_matched_head", ENC, **kw) for kw in ({}, {"restart": 0}, {"restart": 1}))
    assert same(plain.trained_state(), r0.trained_state())          # restart 0 is the plain seed
    assert same(plain.backbone.state_dict(), r1.backbone.state_dict())  # the frozen (random) backbone stays
    assert not same(plain.trained_state(), r1.trained_state())      # the head starts elsewhere
    lm0, lm1 = (build("mlp_adapter_lm", DEC, adapter_layers=1, **kw) for kw in ({}, {"restart": 1}))
    assert same(lm0.lm.state_dict(), lm1.lm.state_dict())
    assert not same(lm0.adapters.state_dict(), lm1.adapters.state_dict())
    # a restart's stream is none of the default streams of other seeds (a pretrained backbone
    # draws no random numbers, so the head of seed s starts from torch.manual_seed(s)'s stream)
    from models.backbone import seed_trained_part
    draws = {}
    for seed in range(20):
        torch.manual_seed(seed)
        draws[("default", seed)] = tuple(torch.rand(4).tolist())
        for restart in (1, 2, 3):
            seed_trained_part({"seed": seed, "restart": restart})
            draws[(restart, seed)] = tuple(torch.rand(4).tolist())
    assert len(set(draws.values())) == len(draws)


def test_disjoint_val_split():
    """Validation indices come from the train split, class-balanced and disjoint from the
    training subset, so model / LR selection never looks at the reported eval split."""
    from data import train_val_indices
    labels = [i % 2 for i in range(500)]
    tr, va = train_val_indices(labels, 64, 40, seed=3)
    assert len(tr) == 64 and len(va) == 40 and not set(tr) & set(va)
    assert sum(labels[i] for i in va) == 20 and sum(labels[i] for i in tr) == 32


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
    assert len(list((runs / "trials").glob("*.json"))) == 6       # every trial's record stays,
    assert not list((runs / "trials").glob("*.pt"))               # only the chosen weights do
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
    assert circuit_param_count(cfg, effective=False) == 32 and circuit_param_count(cfg) == 28
    assert sum(p.numel() for p in m.parameters()) == 32   # rank 1: the CP size closest to 28


def test_gradient_scan_averages_over_effective_parameters():
    """Dead parameters have zero gradient variance; averaging them in would lower the scan's
    level by the dead fraction (a third of qbnet's weights at one layer)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from diagnose import grad_variance
    qnode, shapes = get_circuit({"circuit": "qbnet_circuit", "n_qubits": 3, "n_layers": 1, "device": "torch"})
    torch.manual_seed(0)
    grads = []
    for _ in range(50):
        w = {k: (torch.rand(s) * 2 * torch.pi).requires_grad_() for k, s in sorted(shapes.items())}
        x = (torch.rand(3) * 2 - 1) * torch.pi
        grads.append(torch.cat([g.flatten() for g in torch.autograd.grad(
            torch.stack(list(qnode(x, **w))).mean(), list(w.values()))]))
    var = torch.stack(grads).var(0)
    assert int((var < 1e-12).sum()) == 3                                      # one dead weight per qubit
    assert grad_variance("qbnet_circuit", 3, 1, 50) == pytest.approx(float(var[var > 1e-12].mean()), rel=1e-5)


def test_effective_circuit_params_are_the_ones_outputs_depend_on():
    """A last-layer Z rotation commutes with the Z-type gates after it and with the <Z>
    readout, so no output depends on it; PennyLane's own gradients agree."""
    from circuits import param_counts
    qnode, shapes = get_circuit({"circuit": "qufex_circuit", "n_qubits": 4, "n_layers": 2,
                                 "device": "default.qubit"})
    torch.manual_seed(0)
    w = {k: (torch.rand(s, dtype=torch.float64) * 6).requires_grad_() for k, s in sorted(shapes.items())}
    x = (torch.rand(5, 4, dtype=torch.float64) * 2 - 1) * 3
    out = torch.stack(list(qnode(x, **w)), -1)
    g = torch.autograd.grad((out * torch.randn(5, 4, dtype=torch.float64)).sum(), list(w.values()))
    g = dict(zip(w, g))
    assert g["weights_u1"][-1, :, 1].abs().max() < 1e-12             # last RZ on the first half: dead
    assert (g["weights_u1"][:-1].abs() > 1e-6).all() and (g["weights_u2"].abs() > 1e-6).all()
    assert param_counts({"circuit": "qufex_circuit", "n_qubits": 4, "n_layers": 2}) == (16, 14)
    for c in ("qbnet_circuit", "strongly_entangling", "reupload_circuit"):  # one per qubit
        assert param_counts({"circuit": c, "n_qubits": 4, "n_layers": 2}) == (24, 20)
    head = get_model({"model": "quantum_head", "random_backbone": ENC, "n_qubits": 4, "n_layers": 2})
    lm = get_model({"model": "quantum_adapter_lm", "random_backbone": DEC, "n_qubits": 4, "n_layers": 2,
                    "adapter_layers": 2})
    assert count_parameters(head)["quantum"] == 16 and count_parameters(head)["quantum_effective"] == 14
    assert count_parameters(lm)["quantum"] == 32 and count_parameters(lm)["quantum_effective"] == 28
    assert count_parameters(get_model({"model": "fourier_head", "random_backbone": ENC}))["quantum_effective"] == 0
    from circuits import _PARAM_COUNTS
    _PARAM_COUNTS.clear()
    with torch.no_grad():  # diagnose.py builds models under no_grad, before anything was counted
        assert get_model({"model": "quantum_head", "random_backbone": ENC, "n_qubits": 4}).mixer.n_effective == 6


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


def test_paired_test_values():
    """Mean, std error and wins over shared seeds; t-test p, the exact sign test when every
    seed gives the same difference, and Wilcoxon from 6 seeds."""
    from scipy import stats
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from summarize import paired_test
    a, b = {0: 0.8, 1: 0.7, 2: 0.9, 9: 0.5}, {0: 0.7, 1: 0.7, 2: 0.6}   # seed 9 has no partner
    r = paired_test(a, b)
    assert r["n"] == 3 and r["wins"] == 2
    assert r["mean"] == pytest.approx((0.1 + 0.0 + 0.3) / 3)
    assert r["se"] == pytest.approx(stats.sem([0.1, 0.0, 0.3]))
    assert r["p_t"] == pytest.approx(stats.ttest_rel([0.8, 0.7, 0.9], [0.7, 0.7, 0.6]).pvalue)
    assert r["p_w"] != r["p_w"]                                          # NaN below 6 seeds
    same = paired_test({s: 0.6 for s in range(4)}, {s: 0.5 for s in range(4)})
    assert same["p_t"] == pytest.approx(2 * 0.5 ** 4)                   # exact sign test, not 0
    assert paired_test({0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5})["p_t"] == 1.0
    d = [0.01, 0.02, -0.005, 0.03, 0.015, 0.025]
    w = paired_test({s: 0.5 + x for s, x in enumerate(d)}, {s: 0.5 for s in range(6)})
    assert w["p_w"] == pytest.approx(stats.wilcoxon(d).pvalue)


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


@pytest.mark.parametrize("cfg", [{"shots": 500}, {"diff_method": "parameter-shift"},
                                 {"device": "lightning.qubit"}], ids=["shots", "param-shift", "lightning"])
def test_non_backprop_paths_train_through_trainable_inputs(cfg):
    """In the model the angles come from the trainable compressor, so the broadcast
    inputs need gradients too (parameter-shift alone refuses broadcast tapes)."""
    import warnings
    if cfg.get("device") == "lightning.qubit":
        pytest.importorskip("pennylane_lightning")
    qnode, shapes = get_circuit({"circuit": "qbnet_circuit", "n_qubits": 3, "n_layers": 1, **cfg})
    w = {k: torch.rand(s, requires_grad=True) for k, s in shapes.items()}
    x = torch.rand(4, 3, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out = torch.stack(list(qnode(x, **w)), -1)
    assert out.shape == (4, 3)
    out.sum().backward()
    assert w["weights"].grad.abs().sum() > 0 and x.grad.abs().sum() > 0
    if "shots" not in cfg:  # exact methods agree with backprop
        ref_qnode, _ = get_circuit({"circuit": "qbnet_circuit", "n_qubits": 3, "n_layers": 1})
        x2, w2 = x.detach().clone().requires_grad_(), {k: v.detach().clone().requires_grad_() for k, v in w.items()}
        torch.stack(list(ref_qnode(x2, **w2)), -1).sum().backward()
        assert torch.allclose(x.grad, x2.grad, atol=1e-4) and torch.allclose(w["weights"].grad, w2["weights"].grad,
                                                                            atol=1e-4)


def test_quantum_head_trains_with_finite_shots():
    model = get_model({"model": "quantum_head", "random_backbone": ENC, "n_qubits": 2, "n_layers": 1,
                       "circuit": "qbnet_circuit", "device": "default.qubit", "shots": 200, "angle_norm": "none"})
    feats = torch.randn(3, 32)
    loss = torch.nn.functional.cross_entropy(model.head(feats), torch.tensor([0, 1, 0]))
    loss.backward()
    assert model.compress.net[1].weight.grad.abs().sum() > 0 and model.mixer.weights["weights"].grad is not None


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


def test_random_backbone_embeddings_are_cached_per_seed(hf_assets, tmp_path):
    """A random backbone differs per seed, so its eval embeddings must not be shared."""
    from train_classifier import _cache_key
    real = {"backbone": hf_assets["bert"], "dataset": {"name": hf_assets["sst2"]}, "n_train": 16}
    rand = {**real, "random_backbone": ENC}
    assert _cache_key({**real, "seed": 0}, "eval") == _cache_key({**real, "seed": 1}, "eval")
    assert _cache_key({**rand, "seed": 0}, "eval") != _cache_key({**rand, "seed": 1}, "eval")
    val = {**real, "n_val": 8, "seed": 0}  # the validation set depends on the seed, not on n_train
    assert _cache_key(val, "val") == _cache_key({**val, "n_train": 64}, "val")
    assert _cache_key(val, "val") != _cache_key({**val, "seed": 1}, "val")
    assert _cache_key(val, "train") != _cache_key({**val, "n_train": 64}, "train")


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_precision_classification_backbone(hf_assets, tmp_path, dtype):
    """torch_dtype halves the backbone only: embeddings reach the float32 head as float32."""
    from train_classifier import run
    cfg = {"backbone": hf_assets["bert"], "dataset": {"name": hf_assets["sst2"]}, "max_length": 16,
           "model": "quantum_head", "n_qubits": 4, "device": "torch", "n_train": 16, "n_val": 8,
           "steps": 2, "torch_dtype": dtype, "cache_dir": str(tmp_path / "emb"), "verbose": False}
    assert run(dict(cfg))["selected"] is not None
    assert run({**cfg, "model": "logreg_sk"})["selected"] is not None


def test_training_subsets_are_nested_across_sizes():
    """For a seed: training subsets nested across sizes, one validation set for all of them
    (disjoint from every subset), and different seeds draw different data."""
    import random
    from data import balanced_subsample, train_val_indices
    rng = random.Random(1)
    labels = [rng.randint(0, 1) for _ in range(2000)]
    for seed in range(3):
        sets = [set(balanced_subsample(labels, n, seed)) for n in (16, 32, 128, 1024)]
        assert all(a < b for a, b in zip(sets, sets[1:]))
        split = [train_val_indices(labels, n, 200, seed) for n in (16, 32, 128, 1024, None)]
        trains, vals = [set(t) for t, _ in split], [tuple(sorted(v)) for _, v in split]
        assert all(a < b for a, b in zip(trains, trains[1:]))              # nested, up to all the rest
        assert len(set(vals)) == 1 and not trains[-1] & set(vals[0])       # same val at every size
        assert sum(labels[i] for i in vals[0]) == 100                      # class-balanced
    assert train_val_indices(labels, 16, 200, 0)[0] != train_val_indices(labels, 16, 200, 1)[0]


def test_synthetic_data_is_drawn_like_the_real_data():
    """Offline runs follow the study's protocol too: eval fixed, validation fixed across
    sizes, training sets nested across sizes (and different per seed)."""
    from data import load_classification, load_lm_blocks
    base = {"synthetic": {"n_eval": 40, "seq_len": 8, "vocab_size": 20}, "n_val": 24}
    a, b, c = (load_classification({**base, "n_train": n, "seed": sd}) for n, sd in ((16, 0), (100, 0), (16, 1)))
    assert torch.equal(a["train"][0], b["train"][0][:16]) and torch.equal(a["train"][2], b["train"][2][:16])
    assert len(b["train"][0]) == 100 and len(a["eval"][0]) == 40 and len(a["val"][0]) == 24
    assert torch.equal(a["val"][0], b["val"][0]) and torch.equal(a["eval"][0], b["eval"][0])
    assert torch.equal(a["eval"][0], c["eval"][0])
    assert not torch.equal(a["train"][0], c["train"][0]) and not torch.equal(a["val"][0], c["val"][0])
    ids, _, y = b["train"]
    assert torch.equal((ids == 1).any(1).long(), y)  # label = whether token 1 appears
    lm = {"synthetic": {"vocab_size": 50, "n_eval": 20}, "block_size": 12, "n_val": 18}
    x, z, w = (load_lm_blocks({**lm, "n_train": n, "seed": sd}) for n, sd in ((8, 0), (40, 0), (8, 1)))
    assert torch.equal(x["train"], z["train"][:8]) and not torch.equal(x["train"], w["train"])
    assert torch.equal(x["eval"], w["eval"]) and torch.equal(x["val"], w["val"]) and torch.equal(x["val"], z["val"])
    assert x["eval"].shape == (20, 12) and x["val"].shape == (18, 12) and z["train"].shape == (40, 12)


def test_all_training_data_with_a_validation_set(hf_assets):
    """n_train: null (all of it) with n_val: the validation set is carved out of the train split."""
    from data import load_classification, train_val_indices
    from models.backbone import load_tokenizer
    labels = [i % 2 for i in range(100)]
    for n_train in (None, 20):
        tr, va = train_val_indices(labels, n_train, 10, seed=0)
        assert len(va) == 10 and not set(tr) & set(va)
        assert len(tr) == (90 if n_train is None else 20)
    cfg = {"backbone": hf_assets["bert"], "dataset": {"name": hf_assets["sst2"]}, "max_length": 16, "n_val": 10}
    tok = load_tokenizer(cfg)
    n_all = len(load_classification({**cfg, "n_val": None}, tok)["train"][0])
    d = load_classification(cfg, tok)
    assert len(d["val"][0]) == 10 and len(d["train"][0]) == n_all - 10


def test_exponent_notation_is_a_number_everywhere(tmp_path):
    """PyYAML reads 1e-3 as a string (YAML 1.1 wants 1.0e-3); --set, --tune, model specs and
    config files must all give the float, or the optimizer crashes on lr='1e-3'."""
    from utils import load_config
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from low_data_sweep import parse_spec, parse_tune
    cfg = tmp_path / "c.yaml"
    cfg.write_text("lr: 1e-3\nmixer_l2: 3E-4\nname: e5\n")
    c = load_config(str(cfg), ["weight_decay=1e-2", "dataset.n=2e3"])
    assert (c["lr"], c["mixer_l2"], c["weight_decay"], c["dataset"]["n"], c["name"]) == (0.001, 3e-4, 0.01, 2000.0, "e5")
    assert parse_tune(["lr=1e-3,3e-3"]) == {"lr": [0.001, 0.003]}
    assert parse_spec("fourier_l2_head@mixer_l2=1e-4")[1] == {"mixer_l2": 1e-4}


def test_resume_drops_trials_of_an_interrupted_run(tmp_path):
    """A tuned run killed after some trials leaves them in *.trials.csv; on --resume it is
    run again from its first trial, so those rows would otherwise appear twice."""
    import csv
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "main.csv"
    cmd = [sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml", "--resume",
           "--set", "n_val=8", "steps=4", "output_dir=null", "--tune", "lr=1e-3,3e-3",
           "--models", "linear_head", "--n-train", "16", "--seeds", "0", "1", "--out", str(out)]
    subprocess.run(cmd, cwd=root, check=True, capture_output=True)
    rows = list(csv.DictReader(open(out)))
    trials = list(csv.DictReader(open(tmp_path / "main.trials.csv")))
    assert len(rows) == 2 and len(trials) == 4
    with open(out, "w", newline="") as f:  # as if seed 1 had been killed after its trials
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerow(rows[0])
    text = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout
    assert "dropped 2 trials of runs that are run again" in text
    trials = list(csv.DictReader(open(tmp_path / "main.trials.csv")))
    assert sorted((t["seed"], t["hp"]) for t in trials) == sorted(
        (s, f"lr={lr}") for s in ("0", "1") for lr in ("0.001", "0.003"))


def test_resume_reruns_a_run_tuned_on_another_grid(tmp_path):
    """Adding restarts (or any grid change) must not leave old single-start rows in a resumed CSV."""
    import csv
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "main.csv"
    cmd = [sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml", "--resume",
           "--set", "n_val=8", "steps=4", "output_dir=null", "--tune", "lr=0.001",
           "--models", "mlp_matched_head", "linear_head", "--n-train", "16", "--seeds", "0", "--out", str(out)]
    run = lambda c: subprocess.run(c, cwd=root, check=True, capture_output=True, text=True).stdout  # noqa: E731
    run(cmd)
    first = {r["label"]: r for r in csv.DictReader(open(out))}
    cmd += ["--tune-model", "mlp_matched_head:restart=0,1"]
    timing = tmp_path / "timing.csv"
    timing.write_text("label,train_seconds\nmlp_matched_head,1\nlinear_head,1\n")
    text = run(cmd + ["--estimate", str(timing)])
    assert "1 finished runs were tuned on another grid or run with another config" in text
    assert "1 runs to do, 2 trainings" in text
    assert "kept (--keep-stale)" in run(cmd + ["--keep-stale"])
    assert len(list(csv.DictReader(open(out)))) == 2
    assert "1 finished runs were tuned on another grid or run with another config" in run(cmd)
    rows = {r["label"]: r for r in csv.DictReader(open(out))}
    assert len(rows) == 2 and rows["linear_head"] == first["linear_head"]  # its grid did not change
    assert "restart=" in rows["mlp_matched_head"]["hp"]
    trials = [t["hp"] for t in csv.DictReader(open(tmp_path / "main.trials.csv")) if t["label"] == "mlp_matched_head"]
    assert sorted(trials) == ["lr=0.001;restart=0", "lr=0.001;restart=1"]
    assert "another grid" not in run(cmd) and len(list(csv.DictReader(open(out)))) == 2  # nothing left to do
    # a changed protocol key (steps) makes both runs stale; a changed output_dir does not
    assert "another grid" not in run([a if a != "output_dir=null" else "output_dir=" + str(tmp_path / "r")
                                      for a in cmd])
    assert "2 finished runs were tuned on another grid or run with another config" in run(
        [a if a != "steps=4" else "steps=3" for a in cmd])
    assert len(list(csv.DictReader(open(out)))) == 2


def test_sweep_knows_which_specs_have_mixer_weights(tmp_path):
    """has_mixer decides whether the mixer_lr axis is tuned (and what a resume expects to find
    in *.trials.csv); it must agree with the model a spec builds, overrides included."""
    import csv
    import subprocess
    import warnings
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from low_data_sweep import has_mixer, parse_spec
    from models import MODEL_REGISTRY
    specs = list(MODEL_REGISTRY) + ["quantum_head@mixer=identity", "compress_only_head@mixer=mlp",
                                    "linear_head@mixer=quantum", "bottleneck_adapter_lm@mixer=quantum"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the overrides are warned about: not the model the name says
        for spec in specs:
            name, ov = parse_spec(spec)
            m = get_model({"model": name, "n_qubits": 4, "device": "torch", **ov,
                           "random_backbone": DEC if name.endswith("_lm") else ENC})
            assert has_mixer(spec) == (count_parameters(m)["mixer"] > 0), spec
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "m.csv"
    cmd = [sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml", "--resume",
           "--set", "n_val=8", "steps=2", "output_dir=null", "--tune", "mixer_lr=0.001,0.01",
           "--models", "compress_only_head@mixer=mlp", "quantum_head@mixer=identity", "--n-train", "16",
           "--seeds", "0", "--out", str(out)]
    subprocess.run(cmd, cwd=root, check=True, capture_output=True)
    hp = {r["label"]: r["hp"] for r in csv.DictReader(open(out))}
    assert hp["quantum_head@mixer=identity"] == "" and hp["compress_only_head@mixer=mlp"] in (
        "mixer_lr=0.001", "mixer_lr=0.01")
    text = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout
    assert "another grid" not in text and len(list(csv.DictReader(open(out)))) == 2


def test_figures_give_every_model_its_own_style_and_rank_gaps_by_effective_params(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from summarize import draw_figures, effective_mixer, mixer_label, series_styles
    labels = [f"model_{i}" for i in range(30)] + ["quantum_head"]
    st = series_styles(labels, ["quantum_head"])
    assert list(st)[0] == "quantum_head" and st["quantum_head"]["ls"] == "-"
    assert len({(v["color"], v["marker"]) for v in st.values()}) == len(labels)  # hue x marker, never repeated
    assert effective_mixer((1300, 32, 32, 28)) == 28 and mixer_label((1300, 32, 32, 28)) == "32 (28 effective)"
    assert effective_mixer((1500, 0, 280, 0)) == 280 and mixer_label((1500, 0, 280, 0)) == "280"
    acc = {("quantum_head", 16): {0: 0.6, 1: 0.62}, ("mlp_head", 16): {0: 0.58, 1: 0.6}}
    params = {"quantum_head": (1300, 32, 32, 28), "mlp_head": (1500, 0, 280, 0)}
    args = (["quantum_head", "mlp_head"], ["quantum_head"], [16], acc)
    rest = (params, {"lm": False, "sign": 1.0, "base": {}}, "training examples", "sel_acc", {})
    assert draw_figures(str(tmp_path / "one"), *args, {k: {0: 0.1, 1: 0.2} for k in acc}, *rest)  # one size
    assert (tmp_path / "one.png").exists() and (tmp_path / "one_gengap.png").exists()
    assert not draw_figures(str(tmp_path / "nogap"), *args, {}, *rest)
    assert (tmp_path / "nogap.png").exists() and not (tmp_path / "nogap_gengap.png").exists()


def test_a_value_the_spec_sets_is_not_tuned_over():
    """fourier_cp_head@fourier_rank=match must stay at the matched rank even when
    --tune-model tunes fourier_cp_head's rank (the trial's value used to win)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from low_data_sweep import grid_for
    grid, per_model = {"lr": [1e-3, 3e-3], "mixer_lr": [0.01]}, {"fourier_cp_head": {"fourier_rank": ["match", 4]}}
    assert grid_for("fourier_cp_head@fourier_rank=match", grid, per_model) == grid
    assert grid_for("fourier_cp_head", grid, per_model) == {**grid, "fourier_rank": ["match", 4]}
    assert grid_for("quantum_head@lr=0.01", grid, per_model) == {"mixer_lr": [0.01]}
    # an entry for one exact variant applies to that variant only
    per_model["fourier_cp_head@fourier_rank=match"] = {"restart": [0, 1, 2]}
    assert grid_for("fourier_cp_head@fourier_rank=match", grid, per_model) == {**grid, "restart": [0, 1, 2]}
    assert "restart" not in grid_for("fourier_cp_head", grid, per_model)


def test_tune_model_refuses_an_unknown_model(tmp_path):
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    timing = tmp_path / "timing.csv"
    timing.write_text("label,train_seconds\nquantum_head,1\n")
    r = subprocess.run([sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml",
                        "--set", "n_val=8", "--tune", "lr=0.001", "--tune-model", "fourier_cpp_head:restart=0,1",
                        "--models", "quantum_head", "--out", str(tmp_path / "s.csv"), "--estimate", str(timing)],
                       cwd=root, capture_output=True, text=True)
    assert r.returncode != 0 and "unknown model 'fourier_cpp_head'" in r.stderr
    cmd = [a if a != "fourier_cpp_head:restart=0,1" else "logreg_sk:sk_C=1" for a in r.args]
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    assert r.returncode != 0 and "does not tune scikit-learn" in r.stderr


def test_sweep_estimate_counts_trials_and_skips_finished_rows(tmp_path):
    """--estimate runs nothing; it multiplies each model's timed run by its number of trials."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    timing = tmp_path / "timing.csv"
    timing.write_text("label,train_seconds\nquantum_head,10\nlinear_head,2\n")
    out = tmp_path / "main.csv"
    out.write_text("label,n_train,seed\nquantum_head,16,0\n")  # one finished row
    cmd = [sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml", "--resume",
           "--set", "n_val=8", "--tune", "lr=1e-3,3e-3", "mixer_lr=1e-3,1e-2", "--models", "quantum_head", "linear_head",
           "quantum_head@n_layers=4", "--n-train", "16", "32", "--seeds", "0", "--out", str(out),
           "--estimate", str(timing)]
    text = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout
    # quantum: 1 run left x 4 trials x 10 s; linear: 2 x 2 (no mixer_lr axis) x 2 s;
    # n_layers=4 is not timed, so it gets quantum_head's time: 2 x 4 x 10 s
    assert "5 runs to do, 16 trainings with tuning, about 2 min" in text
    assert "time of quantum_head" in text
    assert out.read_text() == "label,n_train,seed\nquantum_head,16,0\n"  # nothing was written
    # with wall times, each training also pays the (median) loading overhead: 2 s here
    timing.write_text("label,train_seconds,wall_seconds\nquantum_head,10,12\nlinear_head,2,4\nmlp_head,1,30\n")
    text = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout
    assert "about 3 min (each training 2.0 s of loading" in text   # 4x12 + 4x4 + 8x12 = 160 s


def test_config_overriding_what_defines_a_model_is_warned_about():
    import warnings
    base = {"random_backbone": ENC, "n_qubits": 4, "n_layers": 1}
    with pytest.warns(UserWarning, match="entangle=True"):
        get_model({**base, "model": "quantum_noent_head", "entangle": True})
    with pytest.warns(UserWarning, match="mixer='quantum'"):
        get_model({**base, "model": "fourier_head", "mixer": "quantum"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        get_model({**base, "model": "quantum_head", "entangle": False})  # a variant, not an override
        get_model({**base, "model": "quantum_noent_head", "entangle": False})


def test_missing_model_fails_before_loading_anything():
    from train_classifier import run as run_cls
    from train_lm import run as run_lm
    for run in (run_cls, run_lm):
        with pytest.raises(ValueError, match="no model given"):
            run({"backbone": "/nonexistent", "dataset": {"name": "/nonexistent"}})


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


def test_summarize_tells_quantum_models_by_their_circuit_weights(tmp_path):
    rows = [{"label": lab, "n_train": 16, "seed": s, "trainable": 10, "quantum": q, "mixer": 32,
             "sel_acc": 0.6 + 0.01 * s, "val_acc": 0.6}
            for lab, q in (("quantum_head", 32), ("fourier_head@quantum_init_scale=1.0", 0), ("linear_head", 0))
            for s in range(3)]
    (row,) = _table(_summarize(tmp_path, rows), "Headline")
    assert row.startswith("| `quantum_head` |")


def test_summarize_warns_when_pooled_rows_were_run_with_different_configs(tmp_path):
    import csv
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = []
    for name, fp in (("a.csv", "aaa"), ("b.csv", "bbb"), ("old.csv", "")):
        rows = [{"label": lab, "n_train": 16, "seed": s, "trainable": 10, "quantum": 32 * (lab == "quantum_head"),
                 "mixer": 32, "sel_acc": 0.6 + 0.01 * s, "val_acc": 0.6, "config": fp}
                for lab in (f"quantum_head@n_layers={len(paths) + 1}", "linear_head") for s in range(3)]
        paths.append(tmp_path / name)
        with open(paths[-1], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    out = lambda ps: subprocess.run([sys.executable, "scripts/summarize.py", *map(str, ps), "--out",  # noqa: E731
                                     str(tmp_path / "sum")], cwd=root, check=True, capture_output=True, text=True).stdout
    text = out(paths)
    assert "run with different configs" in text and "config aaa in" in text and "config bbb in" in text
    assert "different configs" not in out([paths[0], paths[2]])  # rows without a fingerprint are no evidence


def test_summarize_matches_surrogate_function_class(tmp_path):
    rows = []
    for s in range(3):
        for lab, nq, deg, q, acc in (("quantum_head", 8, 1, 32, 0.70), ("quantum_head@n_qubits=4", 4, 1, 16, 0.65),
                                     ("quantum_head@circuit=reupload_circuit", 8, 2, 48, 0.66),
                                     ("quantum_head@angle_norm=none", 8, 1, 32, 0.66),
                                     ("fourier_head", 8, 1, 0, 0.60), ("fourier_head@n_qubits=4", 4, 1, 0, 0.68),
                                     ("fourier_head@angle_norm=none", 8, 1, 0, 0.69)):
            row = {"label": lab, "n_train": 32, "seed": s, "trainable": 100, "quantum": q, "mixer": 50,
                   "n_qubits": nq, "degree": deg, "sel_acc": acc + 0.01 * s, "val_acc": acc, "sel_train_acc": 0.9}
            if "angle_norm=none" in lab:   # the other rows have no angle_norm, like a CSV from before it existed
                row["angle_norm"] = "none"
            rows.append(row)
    rq1 = dict(r.split(" | ", 1) for r in _table(_summarize(tmp_path, rows), "RQ1"))
    assert "[`fourier_head`]" in rq1["| `quantum_head`"]   # not the 4-qubit or un-normalised one, though they score higher
    assert "[`fourier_head@n_qubits=4`]" in rq1["| `quantum_head@n_qubits=4`"]
    assert "[`fourier_head@angle_norm=none`]" in rq1["| `quantum_head@angle_norm=none`"]
    assert rq1["| `quantum_head@circuit=reupload_circuit`"].startswith("–")     # degree 2: no surrogate in the CSV


def test_angle_norm_none_keeps_every_angle_informative():
    """A LayerNorm over the n pre-angles fixes their mean and variance: at 1 qubit the angle is
    constant, at 2 only signs are left. angle_norm=none passes them on unconstrained."""
    import warnings
    from models.quantum_layers import Compressor
    torch.manual_seed(0)
    x = torch.randn(64, 32)
    with pytest.warns(UserWarning, match="angle_norm=layer with n_qubits=1"):
        assert Compressor(32, 1)(x).abs().max() == 0                          # no input information
    with pytest.warns(UserWarning, match="only the sign"):
        two = Compressor(32, 2)(x)                  # +-tanh(1)*pi, softened only where the two are close
        assert torch.allclose(two[:, 0], -two[:, 1]) and (two.abs() > 2.3).float().mean() > 0.9
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = Compressor(32, 2, "none")(x)
        assert torch.unique(a.round(decimals=3)).numel() > 100
        layer8 = Compressor(32, 8)(x)                                         # mean 0, variance 1 before tanh
        assert torch.allclose(torch.atanh(layer8 / torch.pi).mean(-1), torch.zeros(64), atol=1e-4)
    for name in ("quantum_head", "fourier_head"):
        m = get_model({"model": name, "random_backbone": ENC, "n_qubits": 2, "angle_norm": "none"})
        m.head(torch.randn(3, 32)).sum().backward()


def test_resume_migrates_an_older_csv_header(tmp_path):
    import csv
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "r.csv"
    old_fields = ["label", "model", "n_train", "seed", "trainable", "quantum", "mixer", "hp", "sel_acc",
                  "train_seconds", "retired_column"]  # an older version wrote other columns
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=old_fields)
        w.writeheader()
        w.writerow({"label": "linear_head", "model": "linear_head", "n_train": 16, "seed": 0, "trainable": 66,
                    "quantum": 0, "mixer": 0, "hp": "", "sel_acc": 0.5, "train_seconds": 1, "retired_column": 7})
    subprocess.run([sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml",
                    "--set", "epochs=1", "output_dir=null", "--resume", "--models", "linear_head",
                    "compress_only_head", "--n-train", "16", "--seeds", "0", "--out", str(out)],
                   cwd=root, check=True, capture_output=True)
    rows = list(csv.DictReader(open(out)))
    assert [r["label"] for r in rows] == ["linear_head", "compress_only_head"]  # done row kept, not rerun
    assert all(r["n_train"] == "16" and r["seed"] == "0" for r in rows) and float(rows[1]["sel_acc"]) > 0
    assert "retired_column" not in rows[0] and rows[0]["sel_acc"] == "0.5"


def test_two_qubit_qufex_still_entangles():
    torch.manual_seed(0)
    _, shapes = get_circuit({"circuit": "qufex_circuit", "n_qubits": 2, "n_layers": 2, "device": "torch"})
    w = {k: torch.rand(s) * 6 for k, s in sorted(shapes.items())}
    x = torch.rand(5, 2) * 3
    out = [torch.stack(get_circuit({"circuit": "qufex_circuit", "n_qubits": 2, "n_layers": 2, "entangle": e,
                                    "device": "torch"})[0](x, **w), -1) for e in (True, False)]
    assert not torch.allclose(out[0], out[1], atol=1e-4)


@pytest.mark.parametrize("cfg", [
    {"model": "quantum_head", "random_backbone": ENC},
    {"model": "quantum_adapter_lm", "random_backbone": DEC}], ids=["classifier", "lm"])
def test_trained_state_includes_unfrozen_blocks(cfg):
    cfg = {**cfg, "n_qubits": 4, "device": "torch", "unfreeze_last_n": 1, "gate_init": 0.1}
    torch.manual_seed(0)
    a = get_model(cfg)
    with torch.no_grad():  # move every trained weight away from its initial value
        for p in a.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)
    state = a.trained_state()
    prefix = "backbone." if "head" in cfg["model"] else "lm."
    assert any(k.startswith(prefix) for k in state)                    # the unfrozen block is saved...
    assert len(state) < len(a.state_dict())                              # ...the frozen rest is not
    torch.manual_seed(0)
    b = get_model(cfg)
    b.load_trained_state(state)
    a.eval(), b.eval()
    ids = torch.randint(0, 50, (2, 6))
    out = (lambda m: m(ids, torch.ones_like(ids))) if "head" in cfg["model"] else (lambda m: m(ids).logits)
    assert torch.allclose(out(a), out(b), atol=1e-6)
    with pytest.raises(RuntimeError):                                    # a trained weight missing -> refuse
        b.load_trained_state({k: v for k, v in state.items() if not k.startswith(prefix)})


def test_lm_selected_checkpoint_reproduces_selected_loss(tmp_path):
    from torch.utils.data import DataLoader, TensorDataset
    from data import load_lm_blocks
    from train_lm import mean_loss, run
    from utils import set_seed
    cfg = {"model": "quantum_adapter_lm", "random_backbone": DEC, "synthetic": {"vocab_size": 50, "n_eval": 4},
           "block_size": 8, "n_train": 8, "n_val": 4, "n_qubits": 4, "device": "torch", "unfreeze_last_n": 1,
           "steps": 6, "eval_every": 2, "lr": 0.01, "gate_init": 0.1, "output_dir": str(tmp_path), "verbose": False}
    res = run(dict(cfg))
    set_seed(0)
    model = get_model(cfg)
    model.load_trained_state(torch.load(res["weights_path"], weights_only=True))
    loss = mean_loss(model, DataLoader(TensorDataset(load_lm_blocks(cfg)["eval"]), batch_size=8), "cpu")
    assert loss == pytest.approx(res["selected"]["eval_loss"], abs=1e-6)


def test_adapter_only_checkpoints_still_load():
    cfg = {"model": "quantum_adapter_lm", "random_backbone": DEC, "n_qubits": 4, "device": "torch"}
    a, b = get_model(cfg), get_model(cfg)
    b.load_trained_state({k: v for k, v in a.adapters.state_dict().items()})  # earlier format: adapters only
    assert all(torch.equal(x, y) for x, y in zip(a.adapters.parameters(), b.adapters.parameters()))


def test_scripts_run_on_a_windows_console(tmp_path):
    """cp1252 stdout (Windows + Git Bash or a redirect) and no open() without an encoding
    in our code (Windows' default text encoding is not UTF-8)."""
    import csv
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    flags = [sys.executable, "-X", "warn_default_encoding", "-W", "always::EncodingWarning"]
    out = tmp_path / "s.csv"
    runs = [["scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml", "--set", "epochs=1",
             f"output_dir={tmp_path / 'runs'}", "--models", "quantum_head", "linear_head", "--n-train", "16",
             "--seeds", "0", "1", "--out", str(out)],
            ["scripts/summarize.py", str(out), "--out", str(tmp_path / "sum")],
            ["scripts/diagnose.py", "run", str(tmp_path / "runs" / "quantum_head_n16_s0.json"),
             "--out", str(tmp_path / "d.json")]]
    for args in runs:
        p = subprocess.run(flags + args, cwd=root, env=env, capture_output=True, text=True, encoding="cp1252",
                           errors="replace")
        assert p.returncode == 0, p.stderr[-2000:]
        ours = [line for line in p.stderr.splitlines() if "EncodingWarning" in line and root in line]
        assert not ours, ours
    assert "Δ" in open(tmp_path / "sum.md", encoding="utf-8").read()
    assert list(csv.DictReader(open(out, encoding="utf-8")))[0]["label"] == "quantum_head"
