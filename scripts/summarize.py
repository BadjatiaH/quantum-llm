"""Turn a sweep CSV into the numbers that answer "how big is the advantage?".

    python scripts/summarize.py results/sweep.csv --quantum quantum_head --out results/summary
    python scripts/summarize.py results/main.csv results/rq2.csv --out results/rq2   # pooled

Writes:
  <out>.md    mean ± std accuracy per model and n_train, plus paired comparisons
              of the quantum model against every classical baseline
  <out>.png   accuracy vs training-set size with error bars
  <out>_gengap.png   generalisation gap of each compressed head at the smallest and
              largest size, rows sorted by (effective) mixer parameters

Accuracy is ``sel_acc`` when the sweep had a validation split (eval accuracy
at the best-validation checkpoint, after per-model LR tuning if ``--tune`` was
used), else the final eval accuracy (``final_acc``). Choose with ``--metric``.
``best_acc`` picks the best epoch on the eval set itself, so it is
optimistically biased; don't report it as a result.

The headline row compares each quantum model with the *best* classical model at
each n_train (best by mean validation score, chosen per n; by the eval mean only
when the CSVs have no validation column, which the report then says). Beating a
weak baseline is not an advantage; beating the strongest one is.

Comparisons are paired by seed: the same seed gives every model the same training
subset, batch order and initial weights outside the mixer, so the per-seed
difference removes subset-to-subset noise.

LM adapter sweeps (rows with ``sel_loss``) are scored as −loss (mean token
cross-entropy in nats), so higher is better everywhere: Δ > 0 means the quantum
adapter has lower held-out loss, and the generalisation gap is eval − train loss.
Model families are matched by name, so ``fourier_adapter_lm`` plays the role
of ``fourier_head`` and so on.
"""
import argparse
import csv
import math
import sys
from collections import Counter, defaultdict

import numpy as np


def console_safe():  # same as utils.console_safe, without importing torch
    """Print what the console can encode instead of crashing: on Windows, Python
    writes to Git Bash or a redirected stdout in cp1252, which has no Δ, −, ρ."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


TRAIN_COLUMN = {  # train score at the same checkpoint as the metric (for the generalisation gap)
    "sel_acc": "sel_train_acc", "final_acc": "final_train_acc", "sel_loss": "sel_train_loss"}


# Figures: categorical hues in a fixed, colour-blind-checked order (the dataviz reference
# palette), never cycled; past eight series the marker changes, so no two series share
# both hue and marker. Text and chrome stay in neutral inks.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def effective_mixer(p):
    """Mixer parameters the outputs depend on, from (trainable, quantum, mixer, quantum_effective):
    a circuit's dead weights (last-layer Z rotations, see circuits.param_counts) left out."""
    return p[2] - (p[1] - p[3])


def mixer_label(p):
    e = effective_mixer(p)
    return f"{p[2]:,}" + (f" ({e:,} effective)" if e != p[2] else "")


def series_styles(labels, quantum):
    """One style per model, shared by every figure of a summary: quantum models first (solid,
    heavier), then the classical ones (dashed); hue by position, marker by block of eight."""
    order = [l for l in labels if l in quantum] + [l for l in labels if l not in quantum]
    return {l: {"color": SLOTS[i % len(SLOTS)], "marker": MARKERS[(i // len(SLOTS)) % len(MARKERS)],
                "ls": "-" if l in quantum else (0, (5, 3)), "lw": 1.8 if l in quantum else 1.1}
            for i, l in enumerate(order)}


def draw_figures(out, labels, quantum, ns, acc, gap, params, info, size, metric, rho):
    """<out>.png: score vs training-set size; <out>_gengap.png (when train scores exist):
    generalisation gap per compressed head, rows sorted by effective mixer parameters."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lm, sign = info["lm"], info["sign"]
    styles = series_styles(labels, quantum)
    rc = {"axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
          "text.color": INK, "axes.titlecolor": INK, "legend.frameon": False, "font.size": 9}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(8, 5))
        handles = {}
        for l in labels:
            xs, ms, ss = [], [], []
            for n in ns:
                v = [sign * x for x in acc.get((l, n), {}).values()]
                if v:
                    xs.append(n); ms.append(np.mean(v)); ss.append(np.std(v, ddof=1) if len(v) > 1 else 0)
            if xs:
                st = styles[l]
                handles[l] = ax.errorbar(xs, ms, yerr=ss, color=st["color"], ls=st["ls"], lw=st["lw"],
                                         marker=st["marker"], ms=5, mec="white", mew=0.8, capsize=2.5,
                                         elinewidth=0.8, zorder=3 if l in quantum else 2)
        if info["base"]:  # reference line, named at its end
            b = float(np.mean(list(info["base"].values())))
            ax.axhline(b, color=INK2, ls=(0, (6, 4)), lw=0.75, zorder=1)
            ax.annotate(f"base model {b:.4f}", xy=(1, b), xycoords=("axes fraction", "data"),
                        xytext=(-4, 3), textcoords="offset points", ha="right", va="bottom",
                        fontsize=8, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns, [f"{n:,}" for n in ns])
        ax.minorticks_off()
        ax.set_xlabel(size)
        ax.set_ylabel(f"eval {'loss (nats/token)' if lm else 'accuracy'} ({metric})")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        order = [l for l in styles if l in handles]
        ax.legend([handles[l] for l in order], order, loc="upper left", bbox_to_anchor=(1.01, 1),
                  fontsize=8, ncol=1 if len(order) <= 24 else 2, handlelength=2.6)
        fig.savefig(out + ".png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        rows = [l for l in labels if params[l][2] > 0 and any(gap.get((l, n)) for n in ns)]
        panels = list(dict.fromkeys(n for n in (ns[0], ns[-1]) if any(gap.get((l, n)) for l in rows)))
        if not rows or not panels:
            return False
        rows.sort(key=lambda l: (effective_mixer(params[l]), l))
        fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels) + 2.5, 1.2 + 0.3 * len(rows)),
                                 sharey=True, squeeze=False)
        for ax, n in zip(axes[0], panels):
            for i, l in enumerate(rows):
                g = list(gap.get((l, n), {}).values())
                if g:
                    q = l in quantum
                    ax.errorbar(np.mean(g), i, xerr=np.std(g, ddof=1) if len(g) > 1 else 0,
                                fmt="D" if q else "o", color=SLOTS[0] if q else SLOTS[1], ms=6 if q else 5,
                                mec="white", mew=0.8, capsize=2.5, elinewidth=0.8, zorder=3)
            ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
            r = rho.get(n)
            ax.set_title(f"{n:,} {size}" + (f"  ·  ρ(log params, gap) = {r:+.2f}" if r is not None else ""),
                         fontsize=9)
            ax.set_xlabel("eval − train loss" if lm else "train − eval accuracy")
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        first = axes[0][0]
        first.set_yticks(range(len(rows)), [f"{l}  ·  {mixer_label(params[l])}" for l in rows], fontsize=8)
        first.set_ylim(len(rows) - 0.5, -0.5)  # fewest mixer parameters at the top
        first.set_ylabel("compressed heads, by mixer parameters")
        keys = [plt.Line2D([], [], ls="", marker=m, color=c, ms=6, mec="white", mew=0.8)
                for m, c in (("D", SLOTS[0]), ("o", SLOTS[1]))]
        fig.legend(keys, ["quantum", "classical"], loc="lower right", bbox_to_anchor=(1, 1), ncol=2,
                   fontsize=8)
        fig.tight_layout()
        fig.savefig(out + "_gengap.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    return True

def _blank(v):
    return v in (None, "")


def load(paths, metric=None):
    rows, seen, configs = [], {}, defaultdict(set)
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            part = list(csv.DictReader(f))
        for lab in {r["label"] for r in part}:
            if lab in seen:
                print(f"note: `{lab}` is in both {seen[lab]} and {path}; using {path} where both have a seed")
            seen.setdefault(lab, path)
        for r in part:
            if not _blank(r.get("config")):  # the sweep's config fingerprint (older CSVs: none)
                configs[r["config"]].add(path)
        rows += part
    if len(configs) > 1:
        print("warning: these rows were run with different configs (steps, validation size, circuit, ...), so "
              "comparing them mixes protocols: " +
              "; ".join(f"config {c} in {', '.join(sorted(ps))}" for c, ps in sorted(configs.items())))
    lm = bool(rows) and not _blank(rows[0].get("sel_loss")) and _blank(rows[0].get("sel_acc"))
    if metric is None:
        metric = "sel_loss" if lm else ("sel_acc" if rows and not _blank(rows[0].get("sel_acc")) else "final_acc")
    train_col = TRAIN_COLUMN.get(metric)
    if train_col and not any(not _blank(r.get(train_col)) for r in rows):
        train_col = None
    val_col = "val_loss" if lm else "val_acc"
    sign = -1.0 if ("loss" in metric or "ppl" in metric) else 1.0  # always "higher is better" inside
    val_sign = -1.0 if "loss" in val_col else 1.0                     # selection: higher is better too
    base = defaultdict(list)
    acc = defaultdict(dict)    # (label, n) -> {seed: eval score}
    train = defaultdict(dict)  # (label, n) -> {seed: train score at the same checkpoint}
    val = defaultdict(dict)    # (label, n) -> {seed: validation score}
    plist, fclass = defaultdict(list), defaultdict(list)
    for r in rows:
        if _blank(r.get(metric)):
            continue
        key, seed = (r["label"], int(r["n_train"])), int(r["seed"])
        acc[key][seed] = sign * float(r[metric])
        if not _blank(r.get(val_col)):
            val[key][seed] = val_sign * float(r[val_col])
        if train_col and not _blank(r.get(train_col)):
            train[key][seed] = sign * float(r[train_col])
        if not _blank(r.get("base_loss")):
            base[int(r["n_train"])].append(float(r["base_loss"]))
        q = int(r["quantum"])  # effective: the circuit weights the outputs depend on (older CSVs: all)
        plist[r["label"]].append((int(r["trainable"]), q, int(r.get("mixer") or 0),
                                  int(r.get("quantum_effective") or q)))
        # function class of a compressed head: (qubits, Fourier degree per input, angle_norm,
        # cross-qubit terms), "" if unknown; CSVs from before angle_norm existed only had the
        # LayerNorm, and those from before cross_terms tell it by the circuit's entangle flag
        # or the surrogate's name
        nq = r.get("n_qubits") or ""
        cross = r.get("cross_terms") or ""
        if not cross and nq:
            cross = (r.get("entangle") or "" if q else
                     str(family(r["label"]) != "fourier_sep_head") if family(r["label"]).startswith("fourier") else "")
        fclass[r["label"]].append((nq, r.get("degree") or "", r.get("angle_norm") or ("layer" if nq else ""), cross))
    # median over rows: tuned ranks/layers can change the count from run to run
    params = {l: tuple(int(np.median([p[i] for p in ps])) for i in range(4)) for l, ps in plist.items()}
    labels = list(dict.fromkeys(r["label"] for r in rows if r["label"] in plist))
    ns = sorted({n for _, n in acc})
    info = {"metric": metric, "sign": sign, "lm": lm, "train_col": train_col,
            "fclass": {l: Counter(v).most_common(1)[0][0] for l, v in fclass.items()},
            "base": {n: float(np.mean(v)) for n, v in base.items()}}
    return acc, train, val, params, labels, ns, info


def same_function_class(a, b, fclass):
    """True unless the two models are known to differ in qubits, Fourier degree, angle
    normalisation (which decides the inputs the functions are compared on) or in having
    cross-qubit terms."""
    fa, fb = fclass.get(a, ("",) * 4), fclass.get(b, ("",) * 4)
    return not any(x and y and x != y for x, y in zip(fa, fb))


def family(label):
    """The classification model a label is a variant of: fourier_adapter_lm@x=1 -> fourier_head,
    so both arms share the model families."""
    return label.split("@")[0].replace("_adapter_lm", "_head")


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
            # zero variance: the t statistic is infinite (or 0/0); a p of 0 would overstate two
            # seeds that happen to agree, so use the exact two-sided sign test instead
            out["p_t"] = min(1.0, 2 * 0.5 ** len(d)) if d[0] != 0 else 1.0
        else:
            out["p_t"] = float(stats.ttest_rel([a[s] for s in seeds], [b[s] for s in seeds]).pvalue)
        if len(d) >= 6 and np.any(d != 0):
            out["p_w"] = float(stats.wilcoxon(d).pvalue)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+", help="one or more sweep CSVs (same seeds / n_train; rows are pooled)")
    p.add_argument("--quantum", nargs="+", default=None,
                   help="labels to treat as quantum (default: every model with circuit weights, "
                        "the CSV's `quantum` column)")
    p.add_argument("--out", default="results/summary", help="writes <out>.md, <out>.png and <out>_gengap.png")
    p.add_argument("--metric", default=None,
                   help="CSV column to compare (default: sel_loss for LM sweeps, else sel_acc if present, "
                        "else final_acc)")
    args = p.parse_args()
    console_safe()

    acc, train, val, params, labels, ns, info = load(args.csv, args.metric)
    metric, sign, lm = info["metric"], info["sign"], info["lm"]
    # by its circuit weights, not its name: `fourier_head@quantum_init_scale=1` is classical
    quantum = args.quantum or [l for l in labels if params[l][1] > 0]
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
            spread = f" ± {np.std(v, ddof=1):.{4 if lm else 3}f}" if len(v) > 1 else ""
            cells.append(f"{np.mean(v):.{4 if lm else 3}f}{spread}{ppl}")
        t, q, _, e = params[l]
        lines.append(f"| `{l}` | {t} ({q}{f', {e} effective' if e != q else ''}) | " + " | ".join(cells) + " |")

    lines += ["", "## How to read the comparisons", "",
              f"Δ = mean per-seed difference in {unit} ± std error (Δ > 0: quantum better"
              + ("; for the LM, Δ is the reduction in held-out loss" if lm else "") +
              "); wins = seeds where quantum was better; "
              "p = paired t-test (exact sign test when every seed gives the same difference; Wilcoxon "
              "in brackets when ≥ 6 seeds). With many comparisons, "
              "treat p < 0.05 as suggestive, not conclusive.", ""]
    fmt = ".4f" if lm else ".3f"

    def cell(a, b, p_adj=None):
        r = paired_test(a, b)
        if r["n"] == 0:
            return "–"
        if r["n"] == 1:  # one shared seed: no error bar, no test
            return f"{r['mean']:+{fmt}}, {r['wins']}/1 (one seed: no test)"
        pw = f" [{r['p_w']:.2g}]" if not math.isnan(r["p_w"]) else ""
        ph = f", p_holm={p_adj:.2g}" if p_adj is not None else ""
        return f"{r['mean']:+{fmt}} ± {r['se']:{fmt}}, {r['wins']}/{r['n']}, p={r['p_t']:.2g}{pw}{ph}"

    def family_table(title, note, opponent):
        """quantum − opponent(q, n) for every quantum model and n, Holm-corrected over the table."""
        pairs = [(q, n, opponent(q, n)) for q in quantum for n in ns]
        pairs = [(q, n, c) for q, n, c in pairs if c and paired_test(acc.get((q, n), {}), acc.get((c, n), {}))["n"]]
        if not pairs:
            return []
        raw = [paired_test(acc[(q, n)], acc[(c, n)])["p_t"] for q, n, c in pairs]
        adj = dict(zip([(q, n) for q, n, _ in pairs], holm([1.0 if math.isnan(p) else p for p in raw])))
        opp = {(q, n): c for q, n, c in pairs}
        out = [f"## {title}", "", note, "", "| quantum | " + " | ".join(f"n={n}" for n in ns) + " |",
               "|---|" + "---|" * len(ns)]
        for q in quantum:
            cells = []
            for n in ns:
                c = opp.get((q, n))
                cells.append("–" if c is None else f"{cell(acc[(q, n)], acc[(c, n)], adj[(q, n)])} [`{c}`]")
            out.append(f"| `{q}` | " + " | ".join(cells) + " |")
        return out + [""]

    use_val = all(val.get((l, n)) for l in classical for n in ns if acc.get((l, n)))

    def select_score(c, n):  # choose opponents on validation when available, never on eval
        v = list((val if use_val else acc).get((c, n), {}).values())
        return float(np.mean(v)) if v else -math.inf

    def best_of(cands, match=False):
        """opponent(q, n): the best of ``cands`` at n; with ``match``, only those with
        the same function class as q (same qubits, Fourier degree, angle_norm and cross-qubit terms)."""
        cands = [c for c in cands if c in classical]

        def opponent(q, n):
            pool = [c for c in cands if acc.get((c, n)) and
                    (not match or same_function_class(q, c, info["fclass"]))]
            return max(pool, key=lambda c: select_score(c, n)) if pool else None
        return opponent

    sel_note = (f"chosen per n by mean *validation* {'loss' if lm else 'accuracy'}, so the eval split plays "
                "no part in the choice" if use_val else "chosen per n by the eval mean (no validation "
                "column): this favours the classical side")

    # the exact surrogates: all Fourier terms (an entangling circuit's class), or single-qubit
    # terms only (a circuit without cross-qubit terms); matching the function class picks one
    surrogates = [l for l in classical if family(l) in ("fourier_head", "fourier_sep_head")]
    reg_family = [l for l in classical if family(l) in
                  ("fourier_l2_head", "fourier_spectral_head", "fourier_lowrank_head", "fourier_cp_head")]
    matched = ("Opponents are matched to each quantum model's function class (same number of qubits, "
               "Fourier degree per input and angle_norm, and cross-qubit terms only if the circuit's "
               "outputs have them); – means no such opponent is in these CSVs.")
    lines += family_table(
        "Headline: quantum − best classical",
        f"Best classical model in brackets, {sel_note}. p_holm = Holm-corrected over this table.",
        best_of(classical))
    lines += family_table(
        "RQ1: quantum − exact Fourier surrogate (same function class)",
        "`fourier_head` / `fourier_adapter_lm` can represent every function an entangling circuit can, with free "
        "coefficients; `fourier_sep_head` / `fourier_sep_adapter_lm` every function a circuit without "
        "cross-qubit terms can (`entangle: false`, or qufex with 1 layer). Δ > 0: the circuit's constraints help (inductive bias). Δ ≈ 0: no evidence the "
        f"circuit adds anything a classical model with the same function class lacks. {matched}",
        best_of(surrogates, match=True))
    lines += family_table(
        "RQ2: quantum − best regularised / parameter-limited surrogate",
        "Same function class with L2, spectral penalty, low rank, or a CP factorisation with as many "
        f"parameters as the circuit (best per n, {sel_note}). If the quantum gain over `fourier_head` vanishes "
        f"here, the low-data advantage is explained by regularisation / parameter count. {matched}",
        best_of(reg_family, match=True))

    # Generalisation gap vs parameter count (RQ2, Caro et al. 2022: gap ~ sqrt(T log T / N))
    gap = {k: {s_: train[k][s_] - acc[k][s_] for s_ in acc[k] if s_ in train[k]} for k in acc}
    rho = {}  # n -> Spearman rho(log effective mixer params, gap), for the figure
    if any(gap.values()):
        from scipy import stats
        lines += [f"## Generalisation gap ({'eval − train loss' if lm else 'train − eval accuracy'})", "",
                  "Mixer params = trainable parameters in the part that differs between heads. "
                  "Caro et al. bound the gap of a circuit with T trainable gates by about "
                  "sqrt(T log T / N); `caro` gives that scale for quantum models (T = circuit weights "
                  "the outputs depend on"
                  + ("; not shown for the LM, where tokens are not independent samples). " if lm else "). ") +
                  "ρ = Spearman correlation between log effective mixer params (a circuit's dead weights "
                  "left out) and the gap, across the compressed heads (mixer params > 0; they share "
                  "compressor and output layer, so only the mixer differs). Negative or ~0 ρ means "
                  "parameter count does not explain who overfits.", "",
                  "| model | mixer params | " + " | ".join(f"n={n}" for n in ns) + " |",
                  "|---|---|" + "---|" * len(ns)]
        for l in labels:
            T = params[l][3]
            cells = []
            for n in ns:
                g = list(gap.get((l, n), {}).values())
                caro = f" (caro {math.sqrt(T * math.log(T) / n):.2f})" if T > 1 and not lm else ""
                cells.append(f"{np.mean(g):+{fmt}}{caro}" if g else "–")
            lines.append(f"| `{l}` | {mixer_label(params[l])} | " + " | ".join(cells) + " |")
        rho_cells = []
        for n in ns:
            pts = [(math.log1p(effective_mixer(params[l])), np.mean(list(gap[(l, n)].values())))
                   for l in labels if gap.get((l, n)) and params[l][2] > 0]
            r = stats.spearmanr(*zip(*pts)) if len(pts) >= 4 else None
            if r is not None and not math.isnan(r.statistic):
                rho[n] = float(r.statistic)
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

    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    gengap = draw_figures(args.out, labels, quantum, ns, acc, gap, params, info, size, metric, rho)
    print(f"\nwrote {args.out}.md, {args.out}.png" + (f", {args.out}_gengap.png" if gengap else ""))


if __name__ == "__main__":
    main()
