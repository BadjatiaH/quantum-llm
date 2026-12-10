"""Turn a sweep CSV into the numbers that answer "how big is the advantage?".

    python scripts/summarize.py results/sweep.csv --quantum quantum_head --out results/summary

Writes:
  <out>.md    mean ± std accuracy per model and n_train, plus paired comparisons
              of the quantum model against every classical baseline
  <out>.png   accuracy vs training-set size with error bars

Accuracy is the final-epoch eval accuracy (``final_acc``). ``best_acc`` picks
the best epoch on the eval set itself, so it is optimistically biased; don't
report it as a result.

Comparisons are paired by seed: the same seed gives the same training subset
to every model, so the per-seed difference removes subset-to-subset noise.
"""
import argparse
import csv
import math
from collections import defaultdict

import numpy as np


def load(path):
    rows = list(csv.DictReader(open(path)))
    acc = defaultdict(dict)  # (label, n) -> {seed: acc}
    params = {}
    for r in rows:
        acc[(r["label"], int(r["n_train"]))][int(r["seed"])] = float(r["final_acc"])
        params[r["label"]] = (int(r["trainable"]), int(r["quantum"]))
    labels = list(dict.fromkeys(r["label"] for r in rows))
    ns = sorted({int(r["n_train"]) for r in rows})
    return acc, params, labels, ns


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
    args = p.parse_args()

    acc, params, labels, ns = load(args.csv)
    quantum = args.quantum or [l for l in labels if "quantum" in l]
    classical = [l for l in labels if l not in quantum]

    lines = ["# Sweep summary", "", f"Source: `{args.csv}`. Accuracy = final-epoch eval accuracy, "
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
    for qlab in quantum:
        lines.append(f"### `{qlab}`")
        lines.append("")
        lines.append("| vs | " + " | ".join(f"n={n}" for n in ns) + " |")
        lines.append("|---|" + "---|" * len(ns))
        for c in classical + [x for x in quantum if x != qlab]:
            cells = []
            for n in ns:
                a, b = acc.get((qlab, n), {}), acc.get((c, n), {})
                r = paired_test(a, b)
                if r["n"] == 0:
                    cells.append("–")
                    continue
                pw = f" [{r['p_w']:.2g}]" if not math.isnan(r["p_w"]) else ""
                cells.append(f"{r['mean']:+.3f} ± {r['se']:.3f}, {r['wins']}/{r['n']}, p={r['p_t']:.2g}{pw}")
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
    ax.set_ylabel("eval accuracy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)
    print(f"\nwrote {args.out}.md and {args.out}.png")


if __name__ == "__main__":
    main()
