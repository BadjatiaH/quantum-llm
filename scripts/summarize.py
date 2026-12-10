"""Turn a sweep CSV into the numbers that answer "how big is the advantage?".

    python scripts/summarize.py results/sweep.csv --quantum quantum_head --out results/summary
    python scripts/summarize.py results/main.csv results/rq2.csv --out results/rq2   # pooled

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

LM adapter sweeps (rows with ``sel_loss``) are scored as −loss (mean token
cross-entropy in nats), so higher is better everywhere: Δ > 0 means the quantum
adapter has lower held-out loss, and the generalisation gap is eval − train loss.
Model families are matched by name, so ``fourier_adapter_lm`` plays the role
of ``fourier_head`` and so on.
"""
import argparse
import csv
import math
from collections import defaultdict

import numpy as np


def load(paths, metric=None):
    rows, seen = [], {}
    for path in paths:
        part = list(csv.DictReader(open(path)))
        for lab in {r["label"] for r in part}:
            if lab in seen:
                print(f"warning: `{lab}` is in both {seen[lab]} and {path}; later rows win per seed")
            seen.setdefault(lab, path)
        rows += part
    lm = bool(rows) and rows[0].get("sel_loss") not in (None, "") and rows[0].get("sel_acc") in (None, "")
    if metric is None:
        if lm:
            metric = "sel_loss"
        else:
            metric = "sel_acc" if rows and rows[0].get("sel_acc") not in (None, "") else "final_acc"
    if lm:
        train_col, val_col = "sel_train_loss", "val_loss"
    else:
        train_col = "sel_train_acc" if rows and rows[0].get("sel_train_acc") not in (None, "") else "final_train_acc"
        val_col = "val_acc"
    sign = -1.0 if ("loss" in metric or "ppl" in metric) else 1.0  # always "higher is better" inside
    base = defaultdict(list)
    acc = defaultdict(dict)    # (label, n) -> {seed: eval acc}
    train = defaultdict(dict)  # (label, n) -> {seed: train acc at the same checkpoint}
    val = defaultdict(dict)    # (label, n) -> {seed: validation acc}
    plist = defaultdict(list)
    for r in rows:
        key, seed = (r["label"], int(r["n_train"])), int(r["seed"])
        acc[key][seed] = sign * float(r[metric])
        if r.get(val_col) not in (None, ""):
            val[key][seed] = sign * float(r[val_col])
        if r.get(train_col) not in (None, ""):
            train[key][seed] = sign * float(r[train_col])
        if r.get("base_loss") not in (None, ""):
            base[int(r["n_train"])].append(float(r["base_loss"]))
        plist[r["label"]].append((int(r["trainable"]), int(r["quantum"]), int(r.get("mixer") or 0)))
    # median over rows: tuned ranks/layers can change the count from run to run
    params = {l: tuple(int(np.median([p[i] for p in ps])) for i in range(3)) for l, ps in plist.items()}
    labels = list(dict.fromkeys(r["label"] for r in rows))
    ns = sorted({int(r["n_train"]) for r in rows})
    info = {"metric": metric, "sign": sign, "lm": lm,
            "base": {n: float(np.mean(v)) for n, v in base.items()}}
    return acc, train, val, params, labels, ns, info


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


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
    p.add_argument("csv", nargs="+", help="one or more sweep CSVs (same seeds / n_train; rows are pooled)")
    p.add_argument("--quantum", nargs="+", default=None,
                   help="labels to treat as quantum (default: every label containing 'quantum')")
    p.add_argument("--out", default="results/summary")
    p.add_argument("--metric", default=None, help="CSV column to compare (default: sel_acc if present)")
    args = p.parse_args()

    acc, train, val, params, labels, ns, info = load(args.csv, args.metric)
    metric, sign, lm = info["metric"], info["sign"], info["lm"]
    quantum = args.quantum or [l for l in labels if "quantum" in l]
    classical = [l for l in labels if l not in quantum]
    unit = "accuracy" if sign > 0 else "−loss (nats/token)"
    size = "training blocks" if lm else "training examples"

    lines = ["# Sweep summary", "", f"Source: {', '.join(f'`{c}`' for c in args.csv)}. "
             f"Score = `{metric}` on the eval split, mean ± std over seeds"
             + (" (loss in nats/token; perplexity = exp(loss)); n = training blocks." if lm else "."),
             "", "## Scores", ""]
    lines.append("| model | params (quantum) | " + " | ".join(f"n={n}" for n in ns) + " |")
    lines.append("|---|---|" + "---|" * len(ns))
    if info["base"]:
        lines.append("| base model (no adapter) | 0 | " + " | ".join(
            f"{info['base'][n]:.4f} (ppl {math.exp(info['base'][n]):.2f})" if n in info["base"] else "–"
            for n in ns) + " |")
    for l in labels:
        cells = []
        for n in ns:
            v = [sign * x for x in acc.get((l, n), {}).values()]
            if not v:
                cells.append("–")
                continue
            ppl = f" (ppl {math.exp(np.mean(v)):.2f})" if lm else ""
            cells.append(f"{np.mean(v):.{4 if lm else 3}f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.{4 if lm else 3}f}{ppl}")
        t, q, _ = params[l]
        lines.append(f"| `{l}` | {t} ({q}) | " + " | ".join(cells) + " |")

    lines += ["", "## How to read the comparisons", "",
              f"Δ = mean per-seed difference in {unit} ± std error (Δ > 0: quantum better"
              + ("; for the LM, Δ is the reduction in held-out loss" if lm else "") +
              "); wins = seeds where quantum was better; "
              "p = paired t-test (Wilcoxon in brackets when ≥ 6 seeds). With many comparisons, "
              "treat p < 0.05 as suggestive, not conclusive.", ""]
    fmt = ".4f" if lm else ".3f"

    def cell(a, b, p_adj=None):
        r = paired_test(a, b)
        if r["n"] == 0:
            return "–"
        pw = f" [{r['p_w']:.2g}]" if not math.isnan(r["p_w"]) else ""
        ph = f", p_holm={p_adj:.2g}" if p_adj is not None else ""
        return f"{r['mean']:+{fmt}} ± {r['se']:{fmt}}, {r['wins']}/{r['n']}, p={r['p_t']:.2g}{pw}{ph}"

    def family_table(title, note, opponent):
        """quantum − opponent(n) for every quantum model and n, Holm-corrected over the table."""
        pairs = [(q, n, opponent(n)) for q in quantum for n in ns]
        pairs = [(q, n, c) for q, n, c in pairs if c and paired_test(acc.get((q, n), {}), acc.get((c, n), {}))["n"]]
        if not pairs:
            return []
        raw = [paired_test(acc[(q, n)], acc[(c, n)])["p_t"] for q, n, c in pairs]
        adj = dict(zip([(q, n) for q, n, _ in pairs], holm([1.0 if math.isnan(p) else p for p in raw])))
        out = [f"## {title}", "", note, "", "| quantum | " + " | ".join(f"n={n}" for n in ns) + " |",
               "|---|" + "---|" * len(ns)]
        for q in quantum:
            cells = []
            for n in ns:
                c = opponent(n)
                cells.append("–" if (q, n) not in adj else
                             f"{cell(acc[(q, n)], acc[(c, n)], adj[(q, n)])} [`{c}`]")
            out.append(f"| `{q}` | " + " | ".join(cells) + " |")
        return out + [""]

    use_val = all(val.get((l, n)) for l in classical for n in ns if acc.get((l, n)))

    def select_score(c, n):  # choose opponents on validation when available, never on eval
        src = val if use_val else acc
        v = list(src.get((c, n), {}).values())
        return np.mean(v) if v else -1.0

    def best_of(cands):
        cands = [c for c in cands if c in classical]
        return (lambda n: max(cands, key=lambda c: select_score(c, n))) if cands else (lambda n: None)

    sel_note = (f"chosen per n by mean *validation* {'loss' if lm else 'accuracy'}, so the eval split plays "
                "no part in the choice" if use_val else "chosen per n by the eval mean (no validation "
                "column): this favours the classical side")

    def kind(label):  # fourier_adapter_lm -> fourier_head, so both tasks share the families
        return label.split("@")[0].replace("_adapter_lm", "_head")

    surrogates = [l for l in classical if kind(l) == "fourier_head"]
    reg_family = [l for l in classical if kind(l) in
                  ("fourier_l2_head", "fourier_spectral_head", "fourier_lowrank_head", "fourier_cp_head")]
    lines += family_table(
        "Headline: quantum − best classical",
        f"Best classical model in brackets, {sel_note}. p_holm = Holm-corrected over this table.",
        best_of(classical))
    lines += family_table(
        "RQ1: quantum − exact Fourier surrogate (same function class)",
        "`fourier_head` / `fourier_adapter_lm` can represent every function the circuit can, with free coefficients. "
        "Δ > 0: the circuit's constraints help (inductive bias). Δ ≈ 0: no evidence the circuit "
        "adds anything a classical model with the same function class lacks.", best_of(surrogates))
    lines += family_table(
        "RQ2: quantum − best regularised / parameter-limited surrogate",
        "Same function class with L2, spectral penalty, low rank, or a CP factorisation with as many "
        f"parameters as the circuit (best per n, {sel_note}). If the quantum gain over `fourier_head` vanishes "
        "here, the low-data advantage is explained by regularisation / parameter count.",
        best_of(reg_family))

    # Generalisation gap vs parameter count (RQ2, Caro et al. 2022: gap ~ sqrt(T log T / N))
    gap = {k: {s_: train[k][s_] - acc[k][s_] for s_ in acc[k] if s_ in train[k]} for k in acc}
    if any(gap.values()):
        from scipy import stats
        lines += [f"## Generalisation gap ({'eval − train loss' if lm else 'train − eval accuracy'})", "",
                  "Mixer params = trainable parameters in the part that differs between heads. "
                  "Caro et al. bound the gap of a circuit with T trainable gates by about "
                  "sqrt(T log T / N); `caro` gives that scale for quantum models (T = circuit params"
                  + ("; not shown for the LM, where tokens are not independent samples). " if lm else "). ") +
                  "ρ = Spearman correlation between log mixer params and the gap, across the compressed "
                  "heads (mixer params > 0; they share compressor and output layer, so only the mixer "
                  "differs). Negative or ~0 ρ means parameter count does not explain who overfits.", "",
                  "| model | mixer params | " + " | ".join(f"n={n}" for n in ns) + " |",
                  "|---|---|" + "---|" * len(ns)]
        for l in labels:
            T = params[l][1]
            cells = []
            for n in ns:
                g = list(gap.get((l, n), {}).values())
                caro = f" (caro {math.sqrt(T * math.log(T) / n):.2f})" if T > 1 and not lm else ""
                cells.append(f"{np.mean(g):+{fmt}}{caro}" if g else "–")
            lines.append(f"| `{l}` | {params[l][2]} | " + " | ".join(cells) + " |")
        rho_cells = []
        for n in ns:
            pts = [(math.log1p(params[l][2]), np.mean(list(gap[(l, n)].values())))
                   for l in labels if gap.get((l, n)) and params[l][2] > 0]
            if len(pts) >= 4:
                r = stats.spearmanr(*zip(*pts))
                rho_cells.append(f"{r.statistic:+.2f} (p={r.pvalue:.2g})")
            else:
                rho_cells.append("–")
        lines += ["| ρ(log params, gap) | | " + " | ".join(rho_cells) + " |", ""]

    lines += ["## All pairwise comparisons (quantum − other)", ""]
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
            v = [sign * x for x in acc.get((l, n), {}).values()]
            if v:
                xs.append(n); ms.append(np.mean(v)); ss.append(np.std(v, ddof=1) if len(v) > 1 else 0)
        style = "-" if l in quantum else "--"
        ax.errorbar(xs, ms, yerr=ss, fmt=style + "o", capsize=3, label=l, lw=2 if l in quantum else 1)
    ax.set_xscale("log", base=2)
    if info["base"]:
        ax.axhline(np.mean(list(info["base"].values())), color="k", ls=":", lw=1, label="base model")
    ax.set_xlabel(size)
    ax.set_ylabel(f"eval {'loss (nats/token)' if lm else 'accuracy'} ({metric})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)

    if any(gap.values()):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for ax, n in zip(axes, (ns[0], ns[-1])):
            for l in labels:
                g = list(gap.get((l, n), {}).values())
                if g and params[l][2] > 0:
                    ax.scatter(params[l][2], np.mean(g), marker="*" if l in quantum else "o",
                               s=120 if l in quantum else 50)
                    ax.annotate(l, (params[l][2], np.mean(g)), fontsize=6, alpha=0.8)
            ax.set_xscale("log")
            ax.set_title(f"n_train = {n}")
            ax.set_xlabel("mixer parameters (compressed heads)")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("eval − train loss" if lm else "train − eval accuracy")
        fig.tight_layout()
        fig.savefig(args.out + "_gengap.png", dpi=150)
    print(f"\nwrote {args.out}.md, {args.out}.png" + (f", {args.out}_gengap.png" if any(gap.values()) else ""))


if __name__ == "__main__":
    main()
