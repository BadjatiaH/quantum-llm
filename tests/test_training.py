"""Single runs (train_classifier.py, train_lm.py): the protocol (batch order, checkpoint
selection, base loss), scikit-learn baselines, configs, and the real loading path."""
import os

import pytest
import torch

from models import get_model
from helpers import DEC, ENC


def test_config_keys_are_the_ones_the_code_reads(tmp_path, capsys):
    """utils.CONFIG_KEYS, which typos are checked against, is exactly the set of keys the code
    reads, and the shipped configs use no others. Unknown keys in a config file are warned
    about; --set into a missing or null section creates it, into a scalar fails clearly."""
    import glob
    import re
    import yaml
    from utils import CONFIG_KEYS, load_config
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pattern = re.compile(r"""\b(?:config|cfg)(?:\.get\(|\.setdefault\(|\[)["']([A-Za-z0-9_]+)["']""")
    read = set()
    for path in glob.glob(f"{root}/*.py") + glob.glob(f"{root}/*/*.py"):
        if os.sep + "tests" + os.sep not in path:
            with open(path, encoding="utf-8") as f:
                read |= set(pattern.findall(f.read()))
    assert read == CONFIG_KEYS, (sorted(read - CONFIG_KEYS), sorted(CONFIG_KEYS - read))
    for path in glob.glob(f"{root}/configs/*.yaml"):
        with open(path, encoding="utf-8") as f:
            assert set(yaml.safe_load(f)) <= CONFIG_KEYS, path
    cfg = tmp_path / "c.yaml"
    cfg.write_text("n_layer: 4\ndataset: null\n", encoding="utf-8")
    assert load_config(str(cfg), ["dataset.name=imdb"])["dataset"] == {"name": "imdb"}
    assert "unknown config keys ['n_layer']" in capsys.readouterr().err
    cfg.write_text("dataset: sst2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="dataset is 'sst2', not a mapping"):
        load_config(str(cfg), ["dataset.name=imdb"])


def test_smoke_training_runs():
    from train_classifier import run
    from utils import load_config
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_config(os.path.join(root, "configs/smoke_test.yaml"), ["epochs=2", "verbose=false"])
    res = run(cfg)
    assert 0.0 <= res["final"]["eval_acc"] <= 1.0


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


@pytest.mark.parametrize("name", ["logreg_sk", "svc_rbf_sk"])
def test_sklearn_baselines(name):
    from train_classifier import run
    from utils import load_config
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = run(load_config(os.path.join(root, "configs/smoke_test.yaml"),
                          [f"model={name}", "n_val=32", "verbose=false"]))
    assert res["selected"]["C"] in [0.01, 0.1, 1.0, 10.0, 100.0]
    assert res["params"]["mixer"] == 0 and 0 <= res["selected"]["eval_acc"] <= 1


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
