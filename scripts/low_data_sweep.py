"""Low-data sweep: every head x training-set size x seed, written to one CSV.

This is the experiment that tests the "quantum helps when data is scarce" claim
fairly: same frozen embeddings, same compression, only the mixer changes.

    python scripts/low_data_sweep.py --config configs/sst2_quantum_head.yaml \
        --models linear_head mlp_head compress_only_head quantum_head \
        --n-train 16 32 64 128 256 --seeds 0 1 2 --out results/sweep.csv
"""
import argparse
import copy
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_classifier import run  # noqa: E402
from utils import load_config  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--models", nargs="+",
                   default=["linear_head", "mlp_head", "compress_only_head", "quantum_head"])
    p.add_argument("--n-train", nargs="+", type=int, default=[16, 32, 64, 128, 256])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--out", default="results/sweep.csv")
    args = p.parse_args()

    base = load_config(args.config, args.set)
    base["verbose"] = False
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = ["model", "circuit", "n_qubits", "n_layers", "n_train", "seed",
              "trainable", "quantum", "best_acc", "final_acc", "train_seconds"]
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for n in args.n_train:
            for seed in args.seeds:
                for model in args.models:
                    cfg = copy.deepcopy(base) | {"model": model, "n_train": n, "seed": seed}
                    res = run(cfg)
                    row = {"model": model, "circuit": cfg.get("circuit") if model == "quantum_head" else "",
                           "n_qubits": cfg.get("n_qubits"), "n_layers": cfg.get("n_layers"),
                           "n_train": n, "seed": seed, **{k: res["params"][k] for k in ("trainable", "quantum")},
                           "best_acc": res["best"]["acc"], "final_acc": res["final"]["eval_acc"],
                           "train_seconds": res["train_seconds"]}
                    writer.writerow(row)
                    f.flush()
                    print(f"n={n:4d} seed={seed} {model:20s} final_acc={row['final_acc']:.3f}")


if __name__ == "__main__":
    main()
