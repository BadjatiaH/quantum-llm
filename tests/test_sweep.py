"""The sweep (scripts/low_data_sweep.py): tuning on validation, model specs, --resume,
--estimate, config parsing."""
import os
import sys

from models import count_parameters, get_model
from helpers import DEC, ENC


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
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    trials = list(csv.DictReader(open(tmp_path / "t.trials.csv", encoding="utf-8")))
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
    assert "best classical" in (tmp_path / "s.md").read_text(encoding="utf-8")


def test_a_value_the_spec_sets_is_not_tuned_over():
    """fourier_cp_head@fourier_rank=match must stay at the matched rank even when
    --tune-model tunes fourier_cp_head's rank (the trial's value used to win)."""
    from low_data_sweep import grid_for
    grid, per_model = {"lr": [1e-3, 3e-3], "mixer_lr": [0.01]}, {"fourier_cp_head": {"fourier_rank": ["match", 4]}}
    assert grid_for("fourier_cp_head@fourier_rank=match", grid, per_model) == grid
    assert grid_for("fourier_cp_head", grid, per_model) == {**grid, "fourier_rank": ["match", 4]}
    assert grid_for("quantum_head@lr=0.01", grid, per_model) == {"mixer_lr": [0.01]}
    # an entry for one exact variant applies to that variant only
    per_model["fourier_cp_head@fourier_rank=match"] = {"restart": [0, 1, 2]}
    assert grid_for("fourier_cp_head@fourier_rank=match", grid, per_model) == {**grid, "restart": [0, 1, 2]}
    assert "restart" not in grid_for("fourier_cp_head", grid, per_model)


def test_sweep_refuses_unknown_config_keys(tmp_path):
    """A typo in a variant or a tuning axis would run the default model under a label that says
    otherwise: the sweep stops before running anything. A spec listed twice is run once."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    timing = tmp_path / "timing.csv"
    timing.write_text("label,train_seconds\nquantum_head,1\n", encoding="utf-8")
    cmd = [sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml", "--set", "n_val=8",
           "--n-train", "16", "--seeds", "0", "--out", str(tmp_path / "s.csv"), "--estimate", str(timing)]
    for extra, message in (
            (["--models", "quantum_head@n_layer=4"], "--models quantum_head@n_layer=4: unknown config keys ['n_layer']"),
            (["--models", "quantum_hed"], "--models quantum_hed: unknown model 'quantum_hed'"),
            (["--models", "quantum_head", "--tune", "lrr=0.001"], "--tune: unknown config keys ['lrr']"),
            (["--models", "fourier_cp_head", "--tune-model", "fourier_cp_head:fourier_rnk=1,2"],
             "unknown config keys ['fourier_rnk']")):
        r = subprocess.run(cmd + extra, cwd=root, capture_output=True, text=True)
        assert r.returncode != 0 and message in r.stderr, (extra, r.stderr[-400:])
    r = subprocess.run(cmd + ["--models", "quantum_head@n_layers=4", "quantum_head@n_layers=4"], cwd=root,
                       capture_output=True, text=True)
    assert r.returncode == 0 and "1 runs to do" in r.stdout, r.stdout + r.stderr


def test_tune_model_refuses_an_unknown_model(tmp_path):
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    timing = tmp_path / "timing.csv"
    timing.write_text("label,train_seconds\nquantum_head,1\n", encoding="utf-8")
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
    timing.write_text("label,train_seconds\nquantum_head,10\nlinear_head,2\n", encoding="utf-8")
    out = tmp_path / "main.csv"
    out.write_text("label,n_train,seed\nquantum_head,16,0\n", encoding="utf-8")  # one finished row
    cmd = [sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml", "--resume",
           "--set", "n_val=8", "--tune", "lr=1e-3,3e-3", "mixer_lr=1e-3,1e-2", "--models", "quantum_head", "linear_head",
           "quantum_head@n_layers=4", "--n-train", "16", "32", "--seeds", "0", "--out", str(out),
           "--estimate", str(timing)]
    text = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout
    # quantum: 1 run left x 4 trials x 10 s; linear: 2 x 2 (no mixer_lr axis) x 2 s;
    # n_layers=4 is not timed, so it gets quantum_head's time: 2 x 4 x 10 s
    assert "5 runs to do, 16 trainings with tuning, about 2 min" in text
    assert "time of quantum_head" in text
    assert out.read_text(encoding="utf-8") == "label,n_train,seed\nquantum_head,16,0\n"  # nothing was written
    # with wall times, each training also pays the (median) loading overhead: 2 s here
    timing.write_text("label,train_seconds,wall_seconds\nquantum_head,10,12\nlinear_head,2,4\nmlp_head,1,30\n", encoding="utf-8")
    text = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout
    assert "about 3 min (each training 2.0 s of loading" in text   # 4x12 + 4x4 + 8x12 = 160 s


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
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    trials = list(csv.DictReader(open(tmp_path / "main.trials.csv", encoding="utf-8")))
    assert len(rows) == 2 and len(trials) == 4
    with open(out, "w", newline="", encoding="utf-8") as f:  # as if seed 1 had been killed after its trials
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerow(rows[0])
    text = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout
    assert "dropped 2 trials of runs that are run again" in text
    trials = list(csv.DictReader(open(tmp_path / "main.trials.csv", encoding="utf-8")))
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
    first = {r["label"]: r for r in csv.DictReader(open(out, encoding="utf-8"))}
    cmd += ["--tune-model", "mlp_matched_head:restart=0,1"]
    timing = tmp_path / "timing.csv"
    timing.write_text("label,train_seconds\nmlp_matched_head,1\nlinear_head,1\n", encoding="utf-8")
    text = run(cmd + ["--estimate", str(timing)])
    assert "1 finished runs were tuned on another grid or run with another config" in text
    assert "1 runs to do, 2 trainings" in text
    assert "kept (--keep-stale)" in run(cmd + ["--keep-stale"])
    assert len(list(csv.DictReader(open(out, encoding="utf-8")))) == 2
    assert "1 finished runs were tuned on another grid or run with another config" in run(cmd)
    rows = {r["label"]: r for r in csv.DictReader(open(out, encoding="utf-8"))}
    assert len(rows) == 2 and rows["linear_head"] == first["linear_head"]  # its grid did not change
    assert "restart=" in rows["mlp_matched_head"]["hp"]
    trials = [t["hp"] for t in csv.DictReader(open(tmp_path / "main.trials.csv", encoding="utf-8")) if t["label"] == "mlp_matched_head"]
    assert sorted(trials) == ["lr=0.001;restart=0", "lr=0.001;restart=1"]
    assert "another grid" not in run(cmd) and len(list(csv.DictReader(open(out, encoding="utf-8")))) == 2  # nothing left to do
    # a changed protocol key (steps) makes both runs stale; a changed output_dir does not
    assert "another grid" not in run([a if a != "output_dir=null" else "output_dir=" + str(tmp_path / "r")
                                      for a in cmd])
    assert "2 finished runs were tuned on another grid or run with another config" in run(
        [a if a != "steps=4" else "steps=3" for a in cmd])
    assert len(list(csv.DictReader(open(out, encoding="utf-8")))) == 2


def test_resume_migrates_an_older_csv_header(tmp_path):
    import csv
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "r.csv"
    old_fields = ["label", "model", "n_train", "seed", "trainable", "quantum", "mixer", "hp", "sel_acc",
                  "train_seconds", "retired_column"]  # an older version wrote other columns
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=old_fields)
        w.writeheader()
        w.writerow({"label": "linear_head", "model": "linear_head", "n_train": 16, "seed": 0, "trainable": 66,
                    "quantum": 0, "mixer": 0, "hp": "", "sel_acc": 0.5, "train_seconds": 1, "retired_column": 7})
    subprocess.run([sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml",
                    "--set", "epochs=1", "output_dir=null", "--resume", "--models", "linear_head",
                    "compress_only_head", "--n-train", "16", "--seeds", "0", "--out", str(out)],
                   cwd=root, check=True, capture_output=True)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [r["label"] for r in rows] == ["linear_head", "compress_only_head"]  # done row kept, not rerun
    assert all(r["n_train"] == "16" and r["seed"] == "0" for r in rows) and float(rows[1]["sel_acc"]) > 0
    assert "retired_column" not in rows[0] and rows[0]["sel_acc"] == "0.5"


def test_sweep_knows_which_specs_have_mixer_weights(tmp_path):
    """has_mixer decides whether the mixer_lr axis is tuned (and what a resume expects to find
    in *.trials.csv); it must agree with the model a spec builds, overrides included."""
    import csv
    import subprocess
    import warnings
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
    hp = {r["label"]: r["hp"] for r in csv.DictReader(open(out, encoding="utf-8"))}
    assert hp["quantum_head@mixer=identity"] == "" and hp["compress_only_head@mixer=mlp"] in (
        "mixer_lr=0.001", "mixer_lr=0.01")
    text = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout
    assert "another grid" not in text and len(list(csv.DictReader(open(out, encoding="utf-8")))) == 2


def test_exponent_notation_is_a_number_everywhere(tmp_path):
    """PyYAML reads 1e-3 as a string (YAML 1.1 wants 1.0e-3); --set, --tune, model specs and
    config files must all give the float, or the optimizer crashes on lr='1e-3'."""
    from utils import load_config
    from low_data_sweep import parse_spec, parse_tune
    cfg = tmp_path / "c.yaml"
    cfg.write_text("lr: 1e-3\nmixer_l2: 3E-4\nname: e5\n", encoding="utf-8")
    c = load_config(str(cfg), ["weight_decay=1e-2", "dataset.n=2e3"])
    assert (c["lr"], c["mixer_l2"], c["weight_decay"], c["dataset"]["n"], c["name"]) == (0.001, 3e-4, 0.01, 2000.0, "e5")
    assert parse_tune(["lr=1e-3,3e-3"]) == {"lr": [0.001, 0.003]}
    assert parse_spec("fourier_l2_head@mixer_l2=1e-4")[1] == {"mixer_l2": 1e-4}


def test_function_class_records_cross_terms_from_the_circuit():
    """A 1-layer qufex circuit is entangling by its flag but has no cross-qubit terms in its
    outputs, so its row says cross_terms False and RQ1 pairs it with fourier_sep_head."""
    from low_data_sweep import function_class
    base = {"mixer": "quantum", "circuit": "qufex_circuit", "n_qubits": 4, "angle_norm": "layer"}
    assert function_class({**base, "n_layers": 2}, quantum=True) == (4, 1, "layer", True)
    assert function_class({**base, "n_layers": 1}, quantum=True) == (4, 1, "layer", False)
    assert function_class({**base, "n_layers": 2, "entangle": False}, quantum=True)[3] is False
    sep = {"mixer": "fourier", "fourier_mode": "separable", "n_qubits": 4, "n_layers": 2}
    assert function_class(sep, quantum=False) == (4, 1, "layer", False)
    assert function_class({"mixer": None}, quantum=False) == ("", "", "", "")
