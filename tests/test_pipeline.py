"""End to end: sweep -> summarize -> diagnose for both arms, and the scripts on a Windows
console."""
import os
import sys

import pytest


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
    reps = json.load(open(tmp_path / "d.json", encoding="utf-8"))
    assert len(reps) == 1
    rep = reps[0]
    assert rep["entangle"] is False
    assert rep["meyer_wallach_trained"]["mean"] == pytest.approx(0.0, abs=1e-6)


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
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 6 and all(float(r["sel_loss"]) > 0 and r["base_loss"] for r in rows)
    trials = list(csv.DictReader(open(tmp_path / "lm.trials.csv", encoding="utf-8")))
    assert sum(t["label"] == "bottleneck_adapter_lm" for t in trials) == 2  # no mixer: 1 trial per seed
    subprocess.run([sys.executable, "scripts/summarize.py", str(out), "--out", str(tmp_path / "s")],
                   cwd=root, env=env, check=True, capture_output=True)
    md = (tmp_path / "s.md").read_text(encoding="utf-8")
    assert "base model (no adapter)" in md and "RQ1" in md and "eval − train loss" in md
    subprocess.run([sys.executable, "scripts/diagnose.py", "run", str(runs / "quantum_adapter_lm_n8_s0.json"),
                    "--out", str(tmp_path / "d.json")], cwd=root, env=env, check=True, capture_output=True)
    rep = json.load(open(tmp_path / "d.json", encoding="utf-8"))[0]
    sur = rep["adapters"][0]["fourier_surrogate"]
    assert rep["task"] == "lm" and sur["oracle"]["r2_mean"] > 0.999
    assert sur["oracle"]["eval_loss"] == pytest.approx(rep["eval_loss"], abs=1e-4)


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


def test_every_text_file_access_names_its_encoding():
    """Windows reads and writes text as cp1252 unless told otherwise, and the reports are
    UTF-8 (Δ, ρ): an open() / read_text() / write_text() without encoding= in the code, the
    tests or run_poc.sh's inline Python fails there (reading a report with ρ raises), however
    well it runs here."""
    import ast
    import glob
    import re
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def missing(call):
        f = call.func
        if isinstance(f, ast.Name) and f.id == "open":
            n_pos, mode = 4, call.args[1] if len(call.args) > 1 else next(
                (k.value for k in call.keywords if k.arg == "mode"), None)
            if isinstance(mode, ast.Constant) and "b" in str(mode.value):
                return False
        elif isinstance(f, ast.Attribute) and f.attr in ("read_text", "write_text"):
            n_pos = 1 if f.attr == "read_text" else 2
        else:
            return False
        named = any(k.arg in ("encoding", None) for k in call.keywords)  # None: **kwargs
        return not named and len(call.args) < n_pos

    bad = []
    for pattern in ("*.py", "models/*.py", "circuits/*.py", "scripts/*.py", "tests/*.py"):
        for path in glob.glob(os.path.join(root, pattern)):
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read())
            bad += [f"{os.path.relpath(path, root)}:{node.lineno}" for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and missing(node)]
    with open(os.path.join(root, "scripts", "run_poc.sh"), encoding="utf-8") as f:
        bad += [f"scripts/run_poc.sh: {m}" for m in re.findall(r"\bopen\([^)]*\)", f.read()) if "encoding" not in m]
    assert not bad, bad
