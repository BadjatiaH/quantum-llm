"""Low-data sweep: every head x training-set size x seed, written to one CSV.

Same frozen embeddings, same compression and output layer for every compressed
head; only the mixer changes. That isolates what the circuit contributes.

    python scripts/low_data_sweep.py --config configs/poc_sst2.yaml \
        --models linear_head mlp_head mlp_matched_head fourier_head fourier_sep_head \
                 compress_only_head quantum_noent_head quantum_head \
                 "quantum_head@circuit=reupload_circuit,n_layers=2" \
        --n-train 16 32 64 128 256 1024 --seeds 0 1 2 3 4 --out results/sweep.csv

A model spec ``name@key=value,key=value`` runs a variant with config overrides;
its label in the CSV is the full spec.

Fair tuning (``--tune lr=3e-4,1e-3,3e-3 mixer_lr=1e-3,1e-2``): every model gets
the same grid, and for each (model, n_train, seed) the combination with the best
*validation* accuracy is kept (lower validation loss breaks ties; LM adapters: the
lowest validation loss; needs ``n_val`` in the config). The eval split is never
used for selection. All trials go to ``<out>.trials.csv`` so you can check how
sensitive each model is to its learning rate. Only the chosen trial's weights are
kept (``--keep-trial-weights`` keeps them all). Models without mixer weights
(linear_head, compress_only_head) skip the mixer_lr axis.

``--resume`` skips the (model, n_train, seed) runs already in the CSV, except those
whose recorded trials are not this grid's or whose config fingerprint is not this
config's (``--keep-stale`` keeps those too).
"""
import argparse
import copy
import csv
import itertools
import math
import os
import re
import shutil
import time
import sys


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits import has_cross_terms, max_frequency  # noqa: E402
from models import LM_REGISTRY, MODEL_REGISTRY, SKLEARN_MODELS  # noqa: E402
from train_classifier import run as run_classifier  # noqa: E402
from utils import console_safe, load_config, parse_yaml, report_device, run_stem, unknown_keys  # noqa: E402

DEFAULT_MODELS = ["linear_head", "mlp_head", "mlp_matched_head", "fourier_head", "fourier_sep_head",
                  "compress_only_head", "quantum_noent_head", "quantum_head"]


def run(cfg):
    """Classification heads -> train_classifier; *_adapter_lm -> train_lm (n_train = blocks)."""
    if cfg["model"] in LM_REGISTRY:
        from train_lm import run as run_lm
        return run_lm(cfg)
    return run_classifier(cfg)


def parse_spec(spec):
    """'quantum_head@circuit=qbnet_circuit,n_layers=3' -> ('quantum_head', {...})"""
    name, _, rest = spec.partition("@")
    overrides = {}
    for item in filter(None, rest.split(",")):
        k, v = item.split("=", 1)
        overrides[k.strip()] = parse_yaml(v)
    return name, overrides


def safe_label(spec):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", spec).strip("-")


def parse_tune(items):
    """['lr=1e-3,3e-3', 'mixer_lr=0.01'] -> {'lr': [0.001, 0.003], 'mixer_lr': [0.01]}"""
    grid = {}
    for item in items:
        k, v = item.split("=", 1)
        grid[k] = [parse_yaml(x) for x in v.split(",")]
    return grid


def _score(res):
    """Higher is better: validation accuracy (classification) or -validation loss (LM).
    A run without a usable validation score (none selected, or NaN) ranks last."""
    sel = res["selected"] or {}
    loss = sel.get("val_loss", math.inf)
    loss = math.inf if loss is None or math.isnan(loss) else loss
    if res.get("task") == "lm":
        return (-loss,)
    return (sel.get("val_acc", -1.0), -loss)


def run_tuned(cfg, grid, trials_writer, label, keep_trial_weights=False):
    """Run every grid combination; return the result with the best val accuracy."""
    keys = list(grid)
    best, seen, out_dir, no_mixer, spent = None, set(), cfg.get("output_dir"), False, 0.0
    trial_weights = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        hp = dict(zip(keys, combo))
        if no_mixer:
            hp.pop("mixer_lr", None)  # no mixer weights: this axis changes nothing
        tag = ";".join(f"{k}={v}" for k, v in hp.items())
        if tag in seen:
            continue
        trial = {**cfg, **hp, "run_name": f"{cfg['run_name']}__{safe_label(tag)}"}
        if out_dir:
            trial["output_dir"] = os.path.join(out_dir, "trials")
        res = run(trial)
        spent += res["train_seconds"]
        if res.get("weights_path"):
            trial_weights.append(res["weights_path"])
        if res["params"]["mixer"] == 0:
            no_mixer = True
            hp.pop("mixer_lr", None)
            tag = ";".join(f"{k}={v}" for k, v in hp.items())
        seen.add(tag)
        res["hp"] = tag
        sel = res["selected"] or {}
        trials_writer.writerow({"label": label, "n_train": cfg["n_train"], "seed": cfg["seed"], "hp": tag,
                                "val_acc": sel.get("val_acc"), "sel_acc": sel.get("eval_acc"),
                                "final_acc": res["final"].get("eval_acc"), "val_loss": sel.get("val_loss"),
                                "sel_loss": sel.get("eval_loss"), "final_loss": res["final"].get("eval_loss")})
        if best is None or _score(res) > _score(best):
            best = res
    if out_dir:  # copy the chosen trial to the canonical name diagnose.py expects
        stem = run_stem(cfg)
        src = os.path.splitext(best["weights_path"])[0]
        for ext in (".json", ".pt"):
            shutil.copyfile(src + ext, os.path.join(out_dir, stem + ext))
        best["weights_path"] = os.path.join(out_dir, stem + ".pt")
        if not keep_trial_weights:  # the chosen weights now live under the canonical name; the
            for path in trial_weights:  # trial JSONs stay (small), a full sweep's weights would not
                if os.path.exists(path):
                    os.remove(path)
    best["tune_seconds"] = round(spent, 2)
    best["n_trials"] = len(seen)
    return best


def function_class(cfg, quantum):
    """(n_qubits, Fourier degree per input, angle_norm, cross_terms) of a compressed model, ""
    where it does not apply. summarize.py matches every quantum model with Fourier surrogates
    of the same class: the same basis, on the same inputs (angle_norm decides which angles
    can occur). cross_terms: whether the functions have products of different qubits' terms,
    as an entangling circuit's (circuits.has_cross_terms) and fourier_mode tensor / lowrank /
    cp have; a product circuit (entangle: false), qufex with 1 layer and fourier_mode
    separable have single-qubit terms only."""
    compressed = cfg.get("mixer") is not None and cfg.get("adapter_type") != "bottleneck"
    if not compressed:
        return "", "", "", ""
    degree, cross = "", ""
    if quantum:
        degree, cross = max_frequency(cfg), has_cross_terms(cfg)
    elif cfg.get("mixer") == "fourier":
        degree = cfg.get("fourier_degree") or max_frequency(cfg)
        cross = cfg.get("fourier_mode", "tensor") != "separable"
    return cfg.get("n_qubits", 8), degree, cfg.get("angle_norm", "layer"), cross


def make_row(spec, name, n, seed, res):
    cfg = res["config"]  # includes registry defaults
    sel = res["selected"] or {}
    quantum = res["params"]["quantum"] > 0
    n_qubits, degree, angle_norm, cross_terms = function_class(cfg, quantum)
    row = {"label": spec, "model": name,
           "circuit": cfg.get("circuit", "qufex_circuit") if quantum else "",
           "n_qubits": n_qubits, "n_layers": cfg.get("n_layers") if n_qubits != "" else "", "degree": degree,
           "angle_norm": angle_norm, "cross_terms": cross_terms,
           "entangle": cfg.get("entangle", True) if quantum else "",
           "n_train": n, "seed": seed,
           "trainable": res["params"]["trainable"], "quantum": res["params"]["quantum"],
           "quantum_effective": res["params"].get("quantum_effective", ""),
           "mixer": res["params"]["mixer"], "hp": res["hp"], "sel_step": sel.get("step", ""),
           "train_seconds": res["train_seconds"], "tune_seconds": res.get("tune_seconds", res["train_seconds"]),
           "wall_seconds": res.get("wall_seconds", "")}
    if res.get("task") == "lm":
        row.update({"sel_loss": sel.get("eval_loss", res["final"]["eval_loss"]),
                    "val_loss": sel.get("val_loss", ""),
                    "sel_train_loss": sel.get("train_loss", res["final"]["train_loss"]),
                    "final_loss": res["final"]["eval_loss"], "base_loss": res["base"]["eval_loss"],
                    "train_tokens": res["train_tokens"]})
    else:
        row.update({"sel_acc": sel.get("eval_acc", res["final"]["eval_acc"]),
                    "val_acc": sel.get("val_acc", ""),
                    "final_acc": res["final"]["eval_acc"], "best_acc": res["best"]["acc"],
                    "sel_train_acc": sel.get("train_acc", res["final"]["train_acc"]),
                    "final_train_acc": res["final"]["train_acc"]})
    return row


FIELDS = ["label", "model", "circuit", "n_qubits", "n_layers", "degree", "angle_norm", "cross_terms", "entangle",
          "n_train", "seed",
          "trainable", "quantum", "quantum_effective", "mixer", "hp", "sel_acc", "val_acc", "sel_step", "final_acc",
          "best_acc", "sel_train_acc", "final_train_acc", "train_seconds", "tune_seconds", "wall_seconds",
          # LM adapters (mean token cross-entropy, nats; perplexity = exp)
          "sel_loss", "val_loss", "sel_train_loss", "final_loss", "base_loss", "train_tokens",
          "config"]  # fingerprint of the protocol part of the config (see config_fingerprint)
TRIAL_FIELDS = ["label", "n_train", "seed", "hp", "val_acc", "sel_acc", "final_acc", "val_loss", "sel_loss",
                "final_loss"]


def grid_for(spec, grid, model_grid):
    """The tuning grid of one model spec: the common grid, plus the --tune-model axes given for
    its model name, plus those given for this exact spec, minus any key the spec sets itself
    (``fourier_cp_head@fourier_rank=match`` keeps the matched rank even when fourier_cp_head's
    rank is tuned)."""
    name, overrides = parse_spec(spec)
    g = {**grid, **model_grid.get(name, {}), **(model_grid.get(spec, {}) if spec != name else {})}
    return {k: v for k, v in g.items() if k not in overrides}


def n_trials(grid, has_mixer):
    """Number of runs ``run_tuned`` makes for this grid (no mixer: the mixer_lr axis is dropped)."""
    total = 1
    for k, values in grid.items():
        if has_mixer or k != "mixer_lr":
            total *= len({str(v) for v in values})
    return total


def expected_tags(spec, grid, model_grid, mixer=None):
    """The hp tags run_tuned records for ``spec`` under this grid (empty set: not tuned).
    ``mixer``: whether the model has mixer weights (default: has_mixer(spec)); without, the
    mixer_lr axis is dropped, as run_tuned does once a trial reports no mixer weights."""
    name, _ = parse_spec(spec)
    g = grid_for(spec, grid, model_grid)
    if not g or name in SKLEARN_MODELS:
        return set()
    mixer = has_mixer(spec) if mixer is None else mixer
    keys, tags = list(g), set()
    for combo in itertools.product(*(g[k] for k in keys)):
        hp = dict(zip(keys, combo))
        if not mixer:
            hp.pop("mixer_lr", None)
        tags.add(";".join(f"{k}={v}" for k, v in hp.items()))
    return tags


# config keys that do not change a run's result (where it is saved, how it is printed,
# evaluation batching, device); every other key is part of the protocol
NOT_PROTOCOL = {"model", "n_train", "seed", "run_name", "verbose", "output_dir", "cache_dir", "use_cache",
                "token_cache_dir", "cache_embeddings", "encode_batch_size", "eval_batch_size", "torch_device",
                "prompt", "max_new_tokens"}  # the last two: the sample printed after LM training


def config_fingerprint(config):
    """Short hash of the protocol part of the sweep's config (see NOT_PROTOCOL)."""
    import hashlib
    import json
    proto = {k: v for k, v in config.items() if k not in NOT_PROTOCOL}
    return hashlib.sha1(json.dumps(proto, sort_keys=True, default=str).encode()).hexdigest()[:12]


def stale_runs(rows, trials, specs, sizes, seeds, grid, model_grid, fingerprint=None):
    """Finished runs of this sweep that another protocol produced: their recorded tuning
    trials are not the ones this grid runs, or their config fingerprint is not this config's.
    A run with no recorded trials (untuned, or its *.trials.csv was not kept), or a row from
    before fingerprints were written, gives no evidence on that count and stays."""
    recorded = {}
    for r in trials:
        recorded.setdefault((r["label"], int(r["n_train"]), int(r["seed"])), set()).add(r["hp"])
    stale = set()
    for r in rows:
        key = (r["label"], int(r["n_train"]), int(r["seed"]))
        if key[0] not in specs or key[1] not in sizes or key[2] not in seeds:
            continue
        # either tag set is this grid's: run_tuned drops mixer_lr when the trained model turns
        # out to have no mixer weights, whatever its name suggests
        if key in recorded and recorded[key] not in (expected_tags(key[0], grid, model_grid, True),
                                                     expected_tags(key[0], grid, model_grid, False)):
            stale.add(key)
        if fingerprint and r.get("config") and r["config"] != fingerprint:
            stale.add(key)
    return stale


def _read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def has_mixer(spec):
    """Whether a model spec has mixer weights (the mixer_lr axis then matters), from its
    registry entry and the spec's own overrides (``quantum_head@mixer=identity`` has none)."""
    name, overrides = parse_spec(spec)
    if name in SKLEARN_MODELS:
        return False
    build = MODEL_REGISTRY[name]
    cfg = {**build.defaults, **overrides}
    if build.cls.__name__ == "LinearHeadClassifier" or cfg.get("adapter_type") == "bottleneck":
        return False  # no mixer at all
    return cfg.get("mixer", "quantum") != "identity"  # the identity mixer has no weights


def estimate(todo, grid, model_grid, timing_paths, out):
    """Print how long the runs in ``todo`` [(n, seed, spec)] would take, from the per-run
    times of a stage-0 timing sweep (one untuned run per model at the largest size)."""
    seconds, overheads = {}, []
    for path in timing_paths:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seconds[r["label"]] = float(r["train_seconds"])
                if r.get("wall_seconds"):  # loading tokenizer, data, backbone, cached features
                    overheads.append(max(0.0, float(r["wall_seconds"]) - float(r["train_seconds"])))
    if not seconds:
        raise SystemExit(f"--estimate: no timings in {timing_paths}")
    # the median, not the mean: the first run of a process also pays one-off imports and caching
    overhead = sorted(overheads)[len(overheads) // 2] if overheads else 0.0
    seconds = {k: v + overhead for k, v in seconds.items()}
    by_family = {}
    for lab, t in seconds.items():
        fam = "quantum" if "quantum" in lab else "fourier" if "fourier" in lab else "other"
        by_family.setdefault(fam, []).append(t)

    def per_run(spec, name):  # (seconds per training, how it was obtained)
        if spec in seconds:
            return seconds[spec], ""
        if name in seconds:
            return seconds[name], f"  (time of {name})"
        fam = "quantum" if "quantum" in name else "fourier" if "fourier" in name else "other"
        pool = by_family.get(fam) or list(seconds.values())
        return sorted(pool)[len(pool) // 2], "  (not timed: median of similar models)"

    rows, how = {}, {}
    for n, seed, spec in todo:
        name, _ = parse_spec(spec)
        g = grid_for(spec, grid, model_grid)
        k = n_trials(g, has_mixer(spec)) if g and name not in SKLEARN_MODELS else 1
        t, how[spec] = per_run(spec, name)
        runs, trials, total = rows.get(spec, (0, 0, 0.0))
        rows[spec] = (runs + 1, trials + k, total + k * t)
    total = sum(v[2] for v in rows.values())
    print(f"{out}: {sum(v[0] for v in rows.values())} runs to do, {sum(v[1] for v in rows.values())} "
          f"trainings with tuning, about {_duration(total)}"
          + (f" (each training {overhead:.1f} s of loading plus its own time)" if overhead else ""))
    width = max(map(len, rows), default=0)
    for spec, (runs, trials, t) in sorted(rows.items(), key=lambda kv: -kv[1][2]):
        print(f"  {spec:{width}s}  {runs:4d} runs x {trials / runs:3.0f} trials  {_duration(t):>7s}{how[spec]}")


def _duration(seconds):
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def open_csv(path, fields, resume):
    """Open ``path`` to append rows with ``fields``; return (file, writer, existing rows).

    Without ``resume`` the file is started afresh. With it, the existing rows are
    kept, and a file written with another column set (by an older version of this
    script) is first rewritten with ``fields``, so appended rows line up with the
    header instead of shifting every column."""
    rows = []
    if resume and os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            header = reader.fieldnames or []
        if header != fields:
            dropped = [k for k in header if k not in fields]
            if dropped:
                print(f"warning: {path}: dropping columns no longer written: {dropped}")
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
    f = open(path, "a" if resume and os.path.exists(path) else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=fields)
    if f.tell() == 0:
        writer.writeheader()
    return f, writer, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML config shared by every run (e.g. configs/poc_sst2.yaml)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, as for a single run")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, metavar="SPEC",
                   help="registry names (models/__init__.py), or variants name@key=value,key=value")
    p.add_argument("--n-train", nargs="+", type=int, default=[16, 32, 64, 128, 256], metavar="N",
                   help="training-set sizes (examples; LM adapters: 128-token blocks)")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4], metavar="SEED",
                   help="each seed draws its own training subset, batch order and initialisation")
    p.add_argument("--out", default="results/sweep.csv",
                   help="CSV with one row per (model, size, seed); tuning trials go to <out>.trials.csv")
    p.add_argument("--resume", action="store_true",
                   help="skip rows already in --out (a run tuned on another grid, or run with another "
                        "config, than this sweep's is run again)")
    p.add_argument("--keep-stale", action="store_true",
                   help="with --resume, also keep runs tuned on another grid or run with another config")
    p.add_argument("--tune", nargs="*", default=[], metavar="KEY=V1,V2",
                   help="hyperparameter grid, selected per run on the validation split")
    p.add_argument("--tune-model", nargs="*", default=[], metavar="MODEL:KEY=V1,V2",
                   help="extra grid axes for one model name (all its variants), e.g. "
                        "fourier_l2_head:mixer_l2=1e-4,1e-2, or for one exact variant, e.g. "
                        "fourier_cp_head@fourier_rank=match:restart=0,1,2")
    p.add_argument("--keep-trial-weights", action="store_true",
                   help="keep every tuning trial's weights (default: only the chosen trial's, under the "
                        "run's own name; trial JSONs are always kept)")
    p.add_argument("--estimate", nargs="+", metavar="TIMING_CSV",
                   help="run nothing: print how long this sweep would take, from the per-run times in a "
                        "timing sweep's CSV (run_poc.sh stage 0); with --resume, finished rows are left out")
    args = p.parse_args()
    console_safe()
    # a model, size or seed listed twice would be run twice and counted twice
    args.models, args.n_train, args.seeds = (list(dict.fromkeys(v)) for v in (args.models, args.n_train, args.seeds))
    try:  # one "Loading weights" bar per run (thousands in a sweep) only buries the results
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
    except ImportError:
        pass

    base = load_config(args.config, args.set)
    base["verbose"] = False
    if not args.estimate:
        report_device(base)
    grid = parse_tune(args.tune)
    for spec in args.models:  # a typo here would run the default under a label that says otherwise
        name, overrides = parse_spec(spec)
        if name not in MODEL_REGISTRY and name not in SKLEARN_MODELS:
            raise SystemExit(f"--models {spec}: unknown model '{name}'")
        if unknown_keys(overrides):
            raise SystemExit(f"--models {spec}: unknown config keys {unknown_keys(overrides)}")
    if unknown_keys(grid):
        raise SystemExit(f"--tune: unknown config keys {unknown_keys(grid)}")
    model_grid = {}
    for item in args.tune_model:
        m, _, kv = item.partition(":")
        name = parse_spec(m)[0]
        if name in SKLEARN_MODELS:
            raise SystemExit(f"--tune-model {item}: the sweep does not tune scikit-learn baselines; "
                             "they choose C on validation themselves (sk_C_grid)")
        if name not in MODEL_REGISTRY:  # a typo would silently tune nothing
            raise SystemExit(f"--tune-model {item}: unknown model '{name}'")
        axes = parse_tune([kv])
        if unknown_keys(axes):
            raise SystemExit(f"--tune-model {item}: unknown config keys {unknown_keys(axes)}")
        model_grid.setdefault(m, {}).update(axes)
    if (grid or model_grid) and not base.get("n_val"):
        raise SystemExit("--tune needs a validation split: set n_val in the config")
    trials_path = os.path.splitext(args.out)[0] + ".trials.csv"
    fingerprint = config_fingerprint(base)
    if args.estimate:  # read-only: nothing is run or written
        done = set()
        if args.resume:
            rows = _read_rows(args.out)
            done = {(r["label"], int(r["n_train"]), int(r["seed"])) for r in rows}
            if not args.keep_stale:
                stale = stale_runs(rows, _read_rows(trials_path), set(args.models), set(args.n_train),
                                   set(args.seeds), grid, model_grid, fingerprint)
                if stale:
                    print(f"{args.out}: {len(stale)} finished runs were tuned on another grid or run with "
                          "another config; counted as to do")
                done -= stale
        todo = [(n, seed, spec) for n in args.n_train for seed in args.seeds for spec in args.models
                if (spec, n, seed) not in done]
        estimate(todo, grid, model_grid, args.estimate, args.out)
        return
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    f, writer, old_rows = open_csv(args.out, FIELDS, args.resume)
    done = {(r["label"], int(r["n_train"]), int(r["seed"])) for r in old_rows}
    trials_f, trials, old_trials = open_csv(trials_path, TRIAL_FIELDS, args.resume)
    stale = stale_runs(old_rows, old_trials, set(args.models), set(args.n_train), set(args.seeds),
                       grid, model_grid, fingerprint) if args.resume else set()
    if stale:
        some = ", ".join(f"{l} n={n} seed={sd}" for l, n, sd in sorted(stale)[:3]) + (", ..." if len(stale) > 3 else "")
        what = f"{len(stale)} finished runs were tuned on another grid or run with another config than this sweep's"
        if args.keep_stale:
            print(f"warning: {args.out}: {what} ({some}); kept (--keep-stale)")
        else:  # their rows go; the run is done again with this protocol
            print(f"{args.out}: {what} ({some}); they are run again")
            f.close()
            with open(args.out, "w", newline="", encoding="utf-8") as rf:
                w = csv.DictWriter(rf, fieldnames=FIELDS, extrasaction="ignore")
                w.writeheader()
                w.writerows(r for r in old_rows if (r["label"], int(r["n_train"]), int(r["seed"])) not in stale)
            f = open(args.out, "a", newline="", encoding="utf-8")
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            done -= stale
    unfinished = [r for r in old_trials if (r["label"], int(r["n_train"]), int(r["seed"])) not in done]
    if unfinished:  # trials of an interrupted (or stale) run: it is run again from its first trial
        trials_f.close()
        with open(trials_path, "w", newline="", encoding="utf-8") as tf:
            w = csv.DictWriter(tf, fieldnames=TRIAL_FIELDS)
            w.writeheader()
            w.writerows(r for r in old_trials if r not in unfinished)
        trials_f = open(trials_path, "a", newline="", encoding="utf-8")
        trials = csv.DictWriter(trials_f, fieldnames=TRIAL_FIELDS)
        print(f"{trials_path}: dropped {len(unfinished)} trials of runs that are run again")

    with f:
        for n in args.n_train:
            for seed in args.seeds:
                for spec in args.models:
                    if (spec, n, seed) in done:
                        continue
                    name, overrides = parse_spec(spec)
                    cfg = copy.deepcopy(base) | overrides | {"model": name, "n_train": n, "seed": seed,
                                                             "run_name": safe_label(spec)}
                    g = grid_for(spec, grid, model_grid)
                    t_run = time.time()
                    if g and name not in SKLEARN_MODELS:  # sklearn models tune C on val themselves
                        res = run_tuned(cfg, g, trials, spec, args.keep_trial_weights)
                        trials_f.flush()
                    else:
                        res = run(cfg)
                        res["hp"] = f"C={res['selected']['C']}" if name in SKLEARN_MODELS and res["selected"] else ""
                    res["wall_seconds"] = round(time.time() - t_run, 2)
                    row = make_row(spec, name, n, seed, res) | {"config": fingerprint}
                    writer.writerow(row)
                    f.flush()
                    score = (f"loss={row['sel_loss']:.4f} (base {row['base_loss']:.4f})" if res.get("task") == "lm"
                             else f"acc={row['sel_acc']:.3f}")
                    took = (f"{row['tune_seconds']:.0f}s for {res['n_trials']} trials" if res.get("n_trials")
                            else f"{row['train_seconds']:.0f}s")
                    print(f"n={n:5d} seed={seed} {spec:45s} {score} {row['hp']} ({took})")
    trials_f.close()


if __name__ == "__main__":
    main()
