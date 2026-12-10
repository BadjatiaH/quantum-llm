"""Diagnostics for explaining *why* a quantum head does or doesn't help.

1. Trained-model analysis (needs a run saved by train_classifier.py, train_lm.py
   or the sweep; LM adapter runs are detected automatically):

    python scripts/diagnose.py run runs/poc_sst2/quantum_head_n64_s0.json
    python scripts/diagnose.py run runs/poc_lm/quantum_adapter_lm_n32_s0.json

   For LM adapters the same measures are computed on the angles each token
   sends through the circuit, and the Fourier surrogate is swapped into the LM:
   ``gain_retained`` = (base loss − surrogate loss) / (base loss − quantum loss),
   i.e. the share of the adapter's improvement a classical surrogate keeps.

   Reports, on the eval set:
   - angle saturation      fraction of encoded angles near ±π (tanh saturated;
                           the compressor is pushing inputs to the edge)
   - output usage          per-qubit std of <Z_i>, effective rank of the outputs,
                           and each qubit's share of the output layer
   - entanglement          mean Meyer-Wallach Q of the trained states vs the
                           same circuit with random weights (0 = product state)
   - interaction share     1 - R^2 of the best *separable* Fourier fit to the
                           trained circuit's outputs: the fraction of output
                           variance that comes from cross-qubit terms. ~0 means
                           the trained circuit is effectively a product of
                           single-qubit functions, so entanglement isn't being used.
   - Fourier surrogate     a classical model in the circuit's exact Fourier basis,
                           fitted to the *trained* circuit's outputs, dropped into
                           the head in its place (Schreiber et al. 2023 style):
                             oracle: fitted on 1.25x(#features) random angles queried
                                     from the circuit -> is the trained model
                                     classically reproducible at all?
                             data:   fitted on the training-set angles only ->
                                     can it be reproduced from the data we had?
                           Reports R^2 vs the circuit and eval accuracy/agreement.

2. Trainability scan (no training needed):

    python scripts/diagnose.py scan --circuits qufex_circuit qbnet_circuit reupload_circuit \
        --qubits 2 4 6 8 10 --layers 1 2 4 --out results/grad_scan.csv

   Variance of dC/d(theta), C = mean_i <Z_i>, averaged over all parameters,
   over random weights and inputs. Exponential decay
   with qubit count is the barren-plateau signature: it tells you how far you
   can scale before training stalls.
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits import get_circuit  # noqa: E402


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------
def meyer_wallach(states, n_qubits):
    """Q in [0, 1] for each state in a batch [N, 2^n] (0 = product state)."""
    psi = states.reshape(-1, *([2] * n_qubits))
    purities = []
    for k in range(n_qubits):
        a = torch.movedim(psi, k + 1, 1).reshape(psi.shape[0], 2, -1)
        rho = a @ a.conj().transpose(1, 2)                      # reduced state of qubit k
        purities.append((rho.abs() ** 2).sum(dim=(1, 2)).real)
    return 2 * (1 - torch.stack(purities, 1).mean(1))


def separable_r2(angles, outputs, K):
    """R^2 of the best fit using only per-qubit Fourier terms (no cross terms)."""
    k = torch.arange(1, K + 1, dtype=torch.float64)
    ka = angles.double().unsqueeze(-1) * k
    X = torch.cat([torch.ones(len(angles), 1, dtype=torch.float64),
                   torch.cat([torch.cos(ka), torch.sin(ka)], -1).flatten(1)], 1)
    Y = outputs.double()
    sol = torch.linalg.lstsq(X, Y).solution
    resid = ((X @ sol - Y) ** 2).sum(0)
    total = ((Y - Y.mean(0)) ** 2).sum(0).clamp(min=1e-12)
    return (1 - resid / total).numpy()


def effective_rank(x):
    """Participation ratio of the covariance eigenvalues (1..dim)."""
    ev = torch.linalg.eigvalsh(torch.cov(x.double().T)).clamp(min=0)
    return float(ev.sum() ** 2 / (ev ** 2).sum().clamp(min=1e-12))


# ---------------------------------------------------------------------------
# 1. Trained-model analysis
# ---------------------------------------------------------------------------
def analyze_run(json_path, max_points=2000):
    from circuits import max_frequency
    from data import load_classification
    from models import get_model
    from train_classifier import get_features
    from utils import pick_device, set_seed

    result = json.load(open(json_path))
    config = result["config"]
    weights_path = os.path.splitext(json_path)[0] + ".pt"
    device = pick_device(config)

    tokenizer = None
    if not config.get("synthetic"):
        from models.backbone import load_tokenizer
        tokenizer = load_tokenizer(config)
    data = load_classification(config, tokenizer)
    set_seed(config.get("seed", 0))  # same init as training (matters for random test backbones)
    model = get_model(config).to(device)
    missing, unexpected = model.load_state_dict(torch.load(weights_path), strict=False)
    missing = [m for m in missing if not m.startswith("backbone.")]
    if missing or unexpected:
        raise RuntimeError(f"weights mismatch: missing={missing} unexpected={unexpected}")
    model.eval()
    config = {**config, **model.config}
    if not hasattr(model, "mixer") or not hasattr(model.mixer, "qnode"):
        raise SystemExit("diagnose run: this model has no quantum mixer")

    feats = get_features(model, data, config, device)["eval"][:max_points].to(device)
    n = config.get("n_qubits", 8)
    with torch.no_grad():
        angles = model.compress(feats).float().cpu()
        outs = model.mixer(angles).float()
        weights = {k: w.detach().cpu() for k, w in model.mixer.weights.items()}

        state_qnode, shapes = get_circuit(config, measure="state")
        q_trained = meyer_wallach(state_qnode(angles, **weights), n)
        rand_w = {k: torch.rand(s) * 2 * torch.pi for k, s in shapes.items()}
        q_random = meyer_wallach(state_qnode(angles, **rand_w), n)

        W = model.fc.weight.detach().cpu()                       # [classes, n_qubits]
        contrib = W.abs().sum(0) * outs.std(0)
        contrib = contrib / contrib.sum().clamp(min=1e-12)

    r2_sep = separable_r2(angles, outs, max_frequency(config))
    surrogate = fourier_surrogate(model, config, feats, get_features(model, data, config, device)["train"],
                                  data["eval"][2][:max_points], device)
    report = {
        "run": json_path,
        "eval_acc": (result.get("selected") or result["final"])["eval_acc"],
        "entangle": config.get("entangle", True),
        "angle_saturation_frac": float((angles.abs() > 0.9 * np.pi).float().mean()),
        "angle_std_per_qubit": [round(float(x), 3) for x in angles.std(0)],
        "output_std_per_qubit": [round(float(x), 3) for x in outs.std(0)],
        "output_effective_rank": round(effective_rank(outs), 3),
        "qubit_contribution_share": [round(float(x), 3) for x in contrib],
        "meyer_wallach_trained": {"mean": float(q_trained.mean()), "std": float(q_trained.std())},
        "meyer_wallach_random_weights": {"mean": float(q_random.mean()), "std": float(q_random.std())},
        "separable_r2_per_qubit": [round(float(x), 4) for x in r2_sep],
        "interaction_share": round(float(1 - np.mean(r2_sep)), 4),
        "fourier_surrogate": surrogate,
    }
    return report


@torch.no_grad()
def fourier_surrogate(model, config, eval_feats, train_feats, eval_labels, device, seed=0):
    """Replace the trained circuit with a least-squares fit in its exact Fourier
    basis; report fit quality and the head's eval accuracy with the surrogate."""
    from models.quantum_layers import FourierMixer
    try:
        basis = FourierMixer({**config, "fourier_mode": "tensor"})
    except ValueError as e:  # basis too large for this many qubits
        return {"skipped": str(e)}
    n = config.get("n_qubits", 8)
    phi = lambda a: basis.tensor_features(a.cpu().float()).double()      # noqa: E731
    circuit = lambda a: model.mixer(a.to(device)).double().cpu()         # noqa: E731
    a_eval = model.compress(eval_feats.to(device)).cpu()
    y_eval = circuit(a_eval)
    q_pred = model.fc(y_eval.to(device).float()).argmax(-1).cpu()
    g = torch.Generator().manual_seed(seed)
    n_feat = phi(a_eval[:1]).shape[1]
    fits = {"oracle": (torch.rand(int(1.25 * n_feat), n, generator=g) * 2 - 1) * torch.pi,
            "data": model.compress(train_feats.to(device)).cpu()}
    out = {"n_features": n_feat}
    for name, a_fit in fits.items():
        A = phi(a_fit)  # min-norm least squares; gelsy (QR) is much faster than SVD here
        coef = torch.linalg.lstsq(A, circuit(a_fit), driver="gelsy" if len(A) > A.shape[1] else "gelsd").solution
        y_hat = phi(a_eval) @ coef
        r2 = 1 - ((y_hat - y_eval) ** 2).sum(0) / ((y_eval - y_eval.mean(0)) ** 2).sum(0).clamp(min=1e-12)
        pred = model.fc(y_hat.to(device).float()).argmax(-1).cpu()
        out[name] = {"fit_points": len(a_fit), "r2_mean": round(float(r2.mean()), 4),
                     "eval_acc": round(float((pred == eval_labels).float().mean()), 4),
                     "agreement_with_quantum": round(float((pred == q_pred).float().mean()), 4)}
    out["quantum_eval_acc"] = round(float((q_pred == eval_labels).float().mean()), 4)
    return out


class SurrogateMixer(torch.nn.Module):
    """A fitted Fourier surrogate with the mixer interface: angles -> phi(angles) @ coef."""

    def __init__(self, basis, coef):
        super().__init__()
        self.basis, self.coef = basis, coef

    def forward(self, angles):
        y = self.basis.tensor_features(angles.detach().cpu().float()).double() @ self.coef
        return y.to(angles.device, angles.dtype)


def fit_surrogate(basis, circuit, a_fit):
    A = basis.tensor_features(a_fit.cpu().float()).double()   # min-norm least squares
    return torch.linalg.lstsq(A, circuit(a_fit), driver="gelsy" if len(A) > A.shape[1] else "gelsd").solution


def circuit_stats(mixer, config, angles):
    """Entanglement and interaction measures of a trained mixer on given angles."""
    from circuits import max_frequency
    n = config.get("n_qubits", 8)
    outs = mixer(angles).float().cpu()
    weights = {k: w.detach().cpu() for k, w in mixer.weights.items()}
    state_qnode, shapes = get_circuit(config, measure="state")
    q_trained = meyer_wallach(state_qnode(angles, **weights), n)
    rand_w = {k: torch.rand(sh) * 2 * torch.pi for k, sh in shapes.items()}
    q_random = meyer_wallach(state_qnode(angles, **rand_w), n)
    r2_sep = separable_r2(angles, outs, max_frequency(config))
    return outs, {
        "entangle": config.get("entangle", True),
        "angle_saturation_frac": float((angles.abs() > 0.9 * np.pi).float().mean()),
        "angle_std_per_qubit": [round(float(x), 3) for x in angles.std(0)],
        "output_std_per_qubit": [round(float(x), 3) for x in outs.std(0)],
        "output_effective_rank": round(effective_rank(outs), 3),
        "meyer_wallach_trained": {"mean": float(q_trained.mean()), "std": float(q_trained.std())},
        "meyer_wallach_random_weights": {"mean": float(q_random.mean()), "std": float(q_random.std())},
        "separable_r2_per_qubit": [round(float(x), 4) for x in r2_sep],
        "interaction_share": round(float(1 - np.mean(r2_sep)), 4),
    }


@torch.no_grad()
def analyze_lm_run(json_path, max_tokens=2048, max_fit_tokens=8192, seed=0):
    """Per-token version for LM adapters: circuit statistics on the adapter's
    angles over eval tokens, and the Fourier surrogate swapped *into the LM*:
    how much of the adapter's loss reduction does a classical surrogate keep?"""
    from torch.utils.data import DataLoader, TensorDataset

    from data import load_lm_blocks
    from models import get_model
    from models.quantum_layers import FourierMixer
    from train_lm import mean_loss
    from utils import pick_device, set_seed

    result = json.load(open(json_path))
    config = result["config"]
    device = pick_device(config)
    tokenizer = None
    if not config.get("synthetic"):
        from models.backbone import load_tokenizer
        tokenizer = load_tokenizer(config)
    blocks = load_lm_blocks(config, tokenizer)
    set_seed(config.get("seed", 0))
    model = get_model(config).to(device)
    model.adapters.load_state_dict(torch.load(os.path.splitext(json_path)[0] + ".pt"))
    model.eval()
    config = {**config, **model.config}
    if not all(hasattr(a, "mixer") and hasattr(a.mixer, "qnode") for a in model.adapters):
        raise SystemExit("diagnose run: this model has no quantum mixer")

    ebs = config.get("eval_batch_size", 8)
    eval_loader = DataLoader(TensorDataset(blocks["eval"]), batch_size=ebs)

    def capture(adapter, x_blocks, limit):
        """Angles the adapter's circuit sees on these blocks (first `limit` tokens)."""
        got = []
        h = adapter.compress.register_forward_hook(lambda m, i, o: got.append(o.detach().float().cpu()))
        for (x,) in DataLoader(TensorDataset(x_blocks), batch_size=ebs):
            model(x.to(device))
            if sum(len(t) for t in got) >= limit:
                break
        h.remove()
        return torch.cat(got)[:limit]

    loss_q = mean_loss(model, eval_loader, device)
    loss_base = result["base"]["eval_loss"]
    reports = []
    for idx, adapter in zip(model.adapted_indices, model.adapters):
        a_eval = capture(adapter, blocks["eval"], max_tokens)
        _, stats = circuit_stats(adapter.mixer, config, a_eval[:512])
        rep = {"layer": idx, **stats}
        try:
            basis = FourierMixer({**config, "fourier_mode": "tensor"})
        except ValueError as e:
            rep["fourier_surrogate"] = {"skipped": str(e)}
            reports.append(rep)
            continue
        quantum_mixer = adapter.mixer
        circuit = lambda a: quantum_mixer(a.to(device)).double().cpu()  # noqa: E731
        n, n_feat = config.get("n_qubits", 8), basis.lin.in_features
        g = torch.Generator().manual_seed(seed)
        fits = {"oracle": (torch.rand(int(1.25 * n_feat), n, generator=g) * 2 - 1) * torch.pi,
                "data": capture(adapter, blocks["train"], max_fit_tokens)}
        y_eval = circuit(a_eval)
        sur = {"n_features": n_feat}
        for name, a_fit in fits.items():
            coef = fit_surrogate(basis, circuit, a_fit)
            y_hat = basis.tensor_features(a_eval).double() @ coef
            r2 = 1 - ((y_hat - y_eval) ** 2).sum(0) / ((y_eval - y_eval.mean(0)) ** 2).sum(0).clamp(min=1e-12)
            adapter.mixer = SurrogateMixer(basis, coef)
            loss_s = mean_loss(model, eval_loader, device)
            adapter.mixer = quantum_mixer
            gain_q = loss_base - loss_q
            sur[name] = {"fit_tokens": len(a_fit), "r2_mean": round(float(r2.mean()), 4),
                         "eval_loss": round(loss_s, 5),
                         "gain_retained": round((loss_base - loss_s) / gain_q, 4) if abs(gain_q) > 1e-9 else None}
        rep["fourier_surrogate"] = sur
        reports.append(rep)
    return {"run": json_path, "task": "lm", "eval_loss": round(loss_q, 5), "base_eval_loss": round(loss_base, 5),
            "eval_ppl": round(math.exp(loss_q), 3), "base_eval_ppl": round(math.exp(loss_base), 3),
            "adapters": reports}


# ---------------------------------------------------------------------------
# 2. Trainability scan
# ---------------------------------------------------------------------------
def grad_variance(circuit, n_qubits, n_layers, n_samples=200, seed=0, device="torch"):
    """Mean over all circuit parameters of Var[d C / d theta], where
    C = mean_i <Z_i> (the head reads every qubit), over random weights and inputs."""
    torch.manual_seed(seed)
    qnode, shapes = get_circuit({"circuit": circuit, "n_qubits": n_qubits, "n_layers": n_layers,
                                 "device": device})
    grads = []
    for _ in range(n_samples):
        w = {k: (torch.rand(s) * 2 * torch.pi).requires_grad_() for k, s in sorted(shapes.items())}
        x = (torch.rand(n_qubits) * 2 - 1) * torch.pi
        cost = torch.stack(list(qnode(x, **w))).mean()
        g = torch.autograd.grad(cost, list(w.values()))
        grads.append(torch.cat([t.flatten() for t in g]))
    return float(torch.stack(grads).var(0).mean())


def scan(args):
    rows = []
    for c in args.circuits:
        for L in args.layers:
            for n in args.qubits:
                if c == "qufex_circuit" and n % 2:
                    continue
                v = grad_variance(c, n, L, args.samples, device=args.device)
                rows.append({"circuit": c, "n_layers": L, "n_qubits": n, "grad_var": v})
                print(f"{c:22s} L={L} n={n:2d}  mean Var[dC/dtheta] = {v:.3e}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c in args.circuits:
        for L in args.layers:
            pts = [(r["n_qubits"], r["grad_var"]) for r in rows if r["circuit"] == c and r["n_layers"] == L]
            if pts:
                ax.plot(*zip(*pts), "o-", label=f"{c} L={L}")
    ax.set_yscale("log")
    ax.set_xlabel("qubits")
    ax.set_ylabel("mean Var[∂C/∂θ]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=150)
    print(f"wrote {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("json", nargs="+", help="run JSON(s) saved by train_classifier.py")
    r.add_argument("--out", help="write all reports to this JSON file")
    s = sub.add_parser("scan")
    s.add_argument("--circuits", nargs="+", default=["qufex_circuit", "qbnet_circuit", "reupload_circuit"])
    s.add_argument("--qubits", nargs="+", type=int, default=[2, 4, 6, 8, 10])
    s.add_argument("--layers", nargs="+", type=int, default=[1, 2, 4])
    s.add_argument("--samples", type=int, default=200)
    s.add_argument("--device", default="torch", help="torch (built-in, fast) or a PennyLane device")
    s.add_argument("--out", default="results/grad_scan.csv")
    args = p.parse_args()

    if args.cmd == "scan":
        scan(args)
        return
    reports = [analyze_lm_run(j) if json.load(open(j)).get("task") == "lm" else analyze_run(j)
               for j in args.json]
    for rep in reports:
        print(json.dumps(rep, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(reports, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
