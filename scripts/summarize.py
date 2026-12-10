"""Turn a sweep CSV into the numbers that answer "how big is the advantage?".

    python scripts/summarize.py results/sweep.csv --quantum quantum_head --out results/summary

Writes:
  <out>.md    mean ± std accuracy per model and n_train, plus paired comparisons
              of the quantum model against every classical baseline
  <out>.png   accuracy vs training-set size with error bars

Accuracy is ``sel_acc`` when the sweep had a validation split (eval accuracy
at the best-validation checkpoint, after per-model LR tuning if ``--tune`` was
used), else the final eval accuracy (``final_acc``). Choose with ``--metric``.
``best_acc`` picks the best epoch on the eval set itself, so it is
optimistically biased; don't report it as a result.

The headline row compares each quantum model with the *best* classical model at
each n_train (best by mean accuracy, chosen per n). Beating a weak baseline is
not an advantage; beating the strongest one is.

Comparisons are paired by seed: the same seed gives the same training subset
to every model, so the per-seed difference removes subset-to-subset noise.
"""
import argparse
import csv
import math
from collections import defaultdict

import numpy as np


def load(path, metric=None):
    rows = list(csv.DictReader(open(path)))
    if metric is None:
        metric = "sel_acc" if rows and rows[0].get("sel_acc") not in (None, "") else "final_acc"
    acc = defaultdict(dict)  # (label, n) -> {seed: acc}
    params = {}
    for r in rows:
        acc[(r["label"], int(r["n_train"]))][int(r["seed"])] = float(r[metric])
        params[r["label"]] = (int(r["trainable"]), int(r["quantum"]))
    labels = list(dict.fromkeys(r["label"] for r in rows))
    ns = sorted({int(r["n_train"]) for r in rows})
    return acc, params, labels, ns, metric


def paired_test(a, b):
    """Mean difference a-b over shared seeds, its std error, and p-values."""
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds])
    out = {"n": len(d), "mean": float(d.mean()) if len(d) else float("nan"),
           "se": float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan"),
           "wins": int((d > 0).sum()), "p_t": float("nan"), "p_w": float("nan")}
    if len(d) > 1:
        from scipy import stats
        if np.allclose(d, d[0]):
            out["p_t"] = 0.0 if d[0] != 0 else 1.0
        else:
            out["p_t"] = float(stats.ttest_rel([a[s] for s in seeds], [b[s] for s in seeds]).pvalue)
        if len(d) >= 6 and np.any(d != 0):
            out["p_w"] = float(stats.wilcoxon(d).pvalue)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--quantum", nargs="+", default=None,
                   help="labels to treat as quantum (default: every label containing 'quantum')")
    p.add_argument("--out", default="results/summary")
    p.add_argument("--metric", default=None, help="CSV column to compare (default: sel_acc if present)")
    args = p.parse_args()

    acc, params, labels, ns, metric = load(args.csv, args.metric)
    quantum = args.quantum or [l for l in labels if "quantum" in l]
    classical = [l for l in labels if l not in quantum]

    lines = ["# Sweep summary", "", f"Source: `{args.csv}`. Accuracy = `{metric}` on the eval split, "
             "mean ± std over seeds.", "", "## Accuracy", ""]
    lines.append("| model | params (quantum) | " + " | ".join(f"n={n}" for n in ns) + " |")
    lines.append("|---|---|" + "---|" * len(ns))
    for l in labels:
        cells = []
        for n in ns:
            v = list(acc.get((l, n), {}).values())
            cells.append(f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}" if v else "–")
        t, q = params[l]
        lines.append(f"| `{l}` | {t} ({q}) | " + " | ".join(cells) + " |")

    lines += ["", "## Paired comparisons (quantum − classical)", "",
              "Δ = mean per-seed accuracy difference ± std error; wins = seeds where quantum was higher; "
              "p = paired t-test (Wilcoxon in brackets when ≥ 6 seeds). With many comparisons, "
              "treat p < 0.05 as suggestive, not conclusive.", ""]

    def mean_acc(l, n):
        v = list(acc.get((l, n), {}).values())
        return np.mean(v) if v else -1.0

    best_classical = {n: max(classical, key=lambda c: mean_acc(c, n)) for n in ns} if classical else {}

    def cell(a, b):
        r = paired_test(a, b)
        if r["n"] == 0:
            return "–"
        pw = f" [{r['p_w']:.2g}]" if not math.isnan(r["p_w"]) else ""
        return f"{r['mean']:+.3f} ± {r['se']:.3f}, {r['wins']}/{r['n']}, p={r['p_t']:.2g}{pw}"

    if best_classical:
        lines += ["## Headline: quantum − best classical", "",
                  "Best classical model per n (by mean accuracy) in brackets. The choice uses the eval "
                  "means, which slightly favours the classical side, so a positive Δ here is conservative.",
                  "", "| quantum | " + " | ".join(f"n={n}" for n in ns) + " |",
                  "|---|" + "---|" * len(ns)]
        for qlab in quantum:
            cells = [f"{cell(acc.get((qlab, n), {}), acc.get((best_classical[n], n), {}))} "
                     f"[`{best_classical[n]}`]" for n in ns]
            lines.append(f"| `{qlab}` | " + " | ".join(cells) + " |")
        lines.append("")

    for qlab in quantum:
        lines.append(f"### `{qlab}`")
        lines.append("")
        lines.append("| vs | " + " | ".join(f"n={n}" for n in ns) + " |")
        lines.append("|---|" + "---|" * len(ns))
        for c in classical + [x for x in quantum if x != qlab]:
            cells = [cell(acc.get((qlab, n), {}), acc.get((c, n), {})) for n in ns]
            lines.append(f"| `{c}` | " + " | ".join(cells) + " |")
        lines.append("")

    with open(args.out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for l in labels:
        xs, ms, ss = [], [], []
        for n in ns:
            v = list(acc.get((l, n), {}).values())
            if v:
                xs.append(n); ms.append(np.mean(v)); ss.append(np.std(v, ddof=1) if len(v) > 1 else 0)
        style = "-" if l in quantum else "--"
        ax.errorbar(xs, ms, yerr=ss, fmt=style + "o", capsize=3, label=l, lw=2 if l in quantum else 1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("training examples")
    ax.set_ylabel(f"eval accuracy ({metric})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)
    print(f"\nwrote {args.out}.md and {args.out}.png")


if __name__ == "__main__":
    main()
