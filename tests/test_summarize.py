"""The report (scripts/summarize.py): statistics, opponent choice, function-class matching,
pooling warnings, figures."""
import os
import sys

import pytest


def test_paired_test_values():
    """Mean, std error and wins over shared seeds; t-test p, the exact sign test when every
    seed gives the same difference, and Wilcoxon from 6 seeds."""
    from scipy import stats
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


def _summarize(tmp_path, rows):
    """Write rows as a sweep CSV and return summarize.py's markdown."""
    import csv
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = tmp_path / "rows.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    subprocess.run([sys.executable, "scripts/summarize.py", str(path), "--out", str(tmp_path / "sum")],
                   cwd=root, check=True, capture_output=True)
    return open(tmp_path / "sum.md", encoding="utf-8").read()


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
        with open(paths[-1], "w", newline="", encoding="utf-8") as f:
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


@pytest.mark.parametrize("sep_val,explicit", [(0.62, False), (0.55, True)])
def test_rq1_pairs_a_product_circuit_with_the_single_qubit_surrogate(tmp_path, sep_val, explicit):
    """A product circuit (entangle: false) can only make sums of single-qubit functions, so its
    exact surrogate is fourier_sep_head, an entangling circuit's fourier_head, whichever scores
    higher on validation. CSVs from before the cross_terms column tell it from the entangle
    flag and the surrogate's name."""
    rows = []
    for s in range(3):
        for lab, q, ent, cross, acc in (("quantum_head", 32, "True", "True", 0.70),
                                        ("quantum_noent_head", 32, "False", "False", 0.66),
                                        ("fourier_head", 0, "", "True", 0.60), ("fourier_sep_head", 0, "", "False", sep_val)):
            row = {"label": lab, "n_train": 32, "seed": s, "trainable": 100, "quantum": q, "mixer": 50,
                   "n_qubits": 8, "degree": 1, "angle_norm": "layer", "entangle": ent, "sel_acc": acc + 0.01 * s,
                   "val_acc": acc, "sel_train_acc": 0.9}
            rows.append(row | ({"cross_terms": cross} if explicit else {}))
    rq1 = dict(r.split(" | ", 1) for r in _table(_summarize(tmp_path, rows), "RQ1"))
    assert "[`fourier_head`]" in rq1["| `quantum_head`"]
    assert "[`fourier_sep_head`]" in rq1["| `quantum_noent_head`"]


def test_figures_give_every_model_its_own_style_and_rank_gaps_by_effective_params(tmp_path):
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
