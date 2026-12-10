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
"""
import argparse
import copy
import csv
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_classifier import run  # noqa: E402
from utils import load_config  # noqa: E402

DEFAULT_MODELS = ["linear_head", "mlp_head", "mlp_matched_head", "fourier_head", "fourier_sep_head",
                  "compress_only_head", "quantum_noent_head", "quantum_head"]


def parse_spec(spec):
    """'quantum_head@circuit=qbnet_circuit,n_layers=3' -> ('quantum_head', {...})"""
    name, _, rest = spec.partition("@")
    overrides = {}
    for item in filter(None, rest.split(",")):
        k, v = item.split("=", 1)
        overrides[k.strip()] = yaml.safe_load(v)
    return name, overrides


def safe_label(spec):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", spec).strip("-")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--n-train", nargs="+", type=int, default=[16, 32, 64, 128, 256])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--out", default="results/sweep.csv")
    p.add_argument("--resume", action="store_true", help="skip rows already in --out")
    args = p.parse_args()

    base = load_config(args.config, args.set)
    base["verbose"] = False
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = ["label", "model", "circuit", "n_qubits", "n_layers", "entangle", "n_train", "seed",
              "trainable", "quantum", "final_acc", "best_acc", "final_train_acc", "train_seconds"]

    done = set()
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            done = {(r["label"], int(r["n_train"]), int(r["seed"])) for r in csv.DictReader(f)}
    mode = "a" if done else "w"

    with open(args.out, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not done:
            writer.writeheader()
        for n in args.n_train:
            for seed in args.seeds:
                for spec in args.models:
                    if (spec, n, seed) in done:
                        continue
                    name, overrides = parse_spec(spec)
                    cfg = copy.deepcopy(base) | overrides | {"model": name, "n_train": n, "seed": seed,
                                                             "run_name": safe_label(spec)}
                    res = run(cfg)
                    cfg = res["config"]  # includes registry defaults
                    quantum = res["params"]["quantum"] > 0
                    row = {"label": spec, "model": name,
                           "circuit": cfg.get("circuit", "qufex_circuit") if quantum else "",
                           "n_qubits": cfg.get("n_qubits"), "n_layers": cfg.get("n_layers"),
                           "entangle": cfg.get("entangle", True) if quantum else "",
                           "n_train": n, "seed": seed,
                           "trainable": res["params"]["trainable"], "quantum": res["params"]["quantum"],
                           "final_acc": res["final"]["eval_acc"], "best_acc": res["best"]["acc"],
                           "final_train_acc": res["final"]["train_acc"],
                           "train_seconds": res["train_seconds"]}
                    writer.writerow(row)
                    f.flush()
                    print(f"n={n:5d} seed={seed} {spec:45s} acc={row['final_acc']:.3f} "
                          f"({row['train_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
