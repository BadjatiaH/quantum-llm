"""Fine-tune a classification head on a frozen open-source encoder.

    python train_classifier.py --config configs/sst2_quantum_head.yaml
    python train_classifier.py --config configs/sst2_quantum_head.yaml --set n_train=64 circuit=qbnet_circuit

With a frozen backbone (the default) sentence embeddings are computed once and
cached on disk, so head training is fast and a sweep over heads reuses them.

Training length: ``steps`` (optimizer steps, same for every n_train) or, if
unset, ``epochs``. With ``epochs`` a 16-example run gets 1 step per epoch and a
1024-example run 64, so small-n models are simply undertrained; use ``steps``
for low-data sweeps.

Model selection: with ``n_val`` set, a validation set is drawn from the training
split (disjoint from the training subset). The reported ``selected`` metrics are
the eval accuracy at the checkpoint with the best *validation* accuracy, so the
eval split is never used for any choice. ``best`` (max eval acc over training)
is kept only for reference: it is optimistically biased.
"""
import hashlib
import json
import math
import os
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import load_classification
from models import SKLEARN_MODELS, count_parameters, get_model, model_name
from utils import cli, mixer_lr, param_groups, pick_device, save_json, set_seed


@torch.no_grad()
def encode_all(model, ids, mask, device, batch_size=64):
    model.eval()
    feats = [model.encode(ids[i:i + batch_size].to(device), mask[i:i + batch_size].to(device)).cpu()
             for i in range(0, len(ids), batch_size)]
    return torch.cat(feats)


def _cache_key(config, split):
    keys = ["backbone", "random_backbone", "tokenizer", "torch_dtype", "dataset", "synthetic", "max_length",
            "pooling", "n_eval"]
    # the eval set doesn't depend on n_train/seed and the validation set not on n_train
    # (data.train_val_indices), unless the backbone is random (its weights then depend on the
    # seed); synthetic data is keyed on everything too, to be safe (it is cheap to encode)
    if split == "train" or config.get("synthetic") or config.get("random_backbone"):
        keys += ["n_train", "n_val", "seed"]
    elif split == "val":
        keys += ["n_val", "seed"]
    blob = json.dumps({k: config.get(k) for k in keys} | {"split": split}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def get_features(model, data, config, device):
    cache_dir = config.get("cache_dir", "cache/embeddings")
    out = {}
    for split in [k for k in ("train", "eval", "val") if k in data]:
        path = os.path.join(cache_dir, _cache_key(config, split) + ".pt")
        if config.get("use_cache", True) and os.path.exists(path):
            out[split] = torch.load(path, map_location="cpu", weights_only=True)
            continue
        ids, mask, _ = data[split]
        out[split] = encode_all(model, ids, mask, device, config.get("encode_batch_size", 64))
        if config.get("use_cache", True):
            os.makedirs(cache_dir, exist_ok=True)
            torch.save(out[split], path)
    return out


def evaluate(fn, loader, device):
    correct = total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for *xs, y in loader:
            logits = fn(*[x.to(device) for x in xs])
            loss_sum += nn.functional.cross_entropy(logits, y.to(device), reduction="sum").item()
            correct += (logits.argmax(-1).cpu() == y).sum().item()
            total += len(y)
    return {"acc": correct / total, "loss": loss_sum / total}


def run_sklearn(config):
    """IonQ-style classical baselines: scikit-learn on the full frozen embedding.
    C is chosen on the validation split (``sk_C_grid``); without one, ``sk_C``."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    set_seed(config.get("seed", 0))
    device = pick_device(config)
    tokenizer = None
    if not config.get("synthetic"):
        from models.backbone import load_tokenizer
        tokenizer = load_tokenizer(config)
    data = load_classification(config, tokenizer)
    encoder = get_model({**config, "model": "linear_head", "n_classes": data["n_classes"]}).to(device)
    feats = get_features(encoder, data, config, device)
    splits = [k for k in ("train", "eval", "val") if k in data]
    X = {k: feats[k].float().numpy() for k in splits}
    Y = {k: data[k][2].numpy() for k in splits}

    def make(C):
        if config["model"] == "logreg_sk":  # scikit-learn >= 1.10 takes alpha = 1/C
            try:
                return LogisticRegression(alpha=1.0 / C, max_iter=5000)
            except TypeError:
                return LogisticRegression(C=C, max_iter=5000)
        return SVC(C=C, kernel="rbf", gamma="scale")

    grid = config.get("sk_C_grid", [0.01, 0.1, 1.0, 10.0, 100.0]) if "val" in splits else [config.get("sk_C", 1.0)]
    t0, history, chosen = time.time(), [], None
    for C in grid:
        clf = make(C).fit(X["train"], Y["train"])
        m = {"C": C, **{f"{k}_acc": float((clf.predict(X[k]) == Y[k]).mean()) for k in splits}}
        history.append(m)
        if chosen is None or ("val" in splits and m["val_acc"] > chosen[0]["val_acc"]):
            chosen = (m, clf)
    m, clf = chosen
    n_params = clf.coef_.size + clf.intercept_.size if hasattr(clf, "coef_") else int(clf.dual_coef_.size) + 1
    sel = {"step": 0, "C": m["C"], "eval_acc": m["eval_acc"], "train_acc": m["train_acc"],
           "val_acc": m.get("val_acc"), "val_loss": 0.0} if "val" in splits else None
    result = {"config": config, "params": {"trainable": int(n_params), "quantum": 0, "classical": int(n_params),
                                           "mixer": 0},
              "best": {"acc": max(h["eval_acc"] for h in history), "step": 0},
              "final": {**m, "eval_loss": float("nan")}, "selected": sel, "history": history,
              "train_seconds": round(time.time() - t0, 2)}
    if config.get("output_dir"):
        stem = f"{config.get('run_name', config['model'])}_n{config.get('n_train')}_s{config.get('seed', 0)}"
        save_json(result, os.path.join(config["output_dir"], stem + ".json"))
    if config.get("verbose", True):
        print(f"[{config['model']}] C={m['C']}  train_acc {m['train_acc']:.3f}  eval_acc {m['eval_acc']:.3f}")
    return result


def run(config):
    config = dict(config)  # never modify the caller's config (the sweep reuses it)
    if model_name(config) in SKLEARN_MODELS:
        return run_sklearn(config)
    set_seed(config.get("seed", 0))
    device = pick_device(config)

    tokenizer = None
    if not config.get("synthetic"):
        from models.backbone import load_tokenizer
        tokenizer = load_tokenizer(config)
    data = load_classification(config, tokenizer)
    config.setdefault("n_classes", data["n_classes"])

    model = get_model(config).to(device)
    config = {**config, **getattr(model, "config", {})}  # include registry defaults (e.g. entangle)
    params = count_parameters(model)

    cached = model.backbone_frozen and config.get("cache_embeddings", True)
    splits = [k for k in ("train", "eval", "val") if k in data]
    if cached:
        feats = get_features(model, data, config, device)
        ds = {k: TensorDataset(feats[k], data[k][2]) for k in splits}
        fn = model.head
    else:
        ds = {k: TensorDataset(*data[k]) for k in splits}
        fn = model

    bs = config.get("batch_size", 16)
    # its own generator: every model at a (size, seed) sees the same batches in the same order
    # (the global RNG is also used by model init, by different amounts per model)
    order = torch.Generator().manual_seed(config.get("seed", 0))
    train_loader = DataLoader(ds["train"], batch_size=bs, shuffle=True, generator=order)
    ebs = config.get("eval_batch_size", 256)
    loaders = {k: DataLoader(ds[k], batch_size=ebs) for k in splits}

    opt = torch.optim.AdamW(param_groups(model, config.get("lr", 1e-3), mixer_lr(config),
                                         config.get("weight_decay", 0.01)))
    per_epoch = len(train_loader)
    total = config.get("steps") or config.get("epochs", 20) * per_epoch
    eval_every = config.get("eval_every") or (max(1, total // 20) if config.get("steps") else per_epoch)

    history, best, selected, selected_state = [], {"acc": -1.0}, None, None
    step, t0 = 0, time.time()
    while step < total:
        model.train()  # keeps a frozen backbone in eval mode (see _FrozenEncoderClassifier.train)
        for *xs, y in train_loader:
            loss = nn.functional.cross_entropy(fn(*[x.to(device) for x in xs]), y.to(device))
            reg = model.penalty() if hasattr(model, "penalty") else None
            if reg is not None:
                loss = loss + reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % eval_every and step != total:
                continue
            model.eval()
            metrics = {"step": step, "epoch": round(step / per_epoch, 2)}
            for k in splits:
                metrics.update({f"{k}_{m}": v for m, v in evaluate(fn, loaders[k], device).items()})
            history.append(metrics)
            if metrics["eval_acc"] > best["acc"]:
                best = {"acc": metrics["eval_acc"], "step": step}
            # best val accuracy; ties (common with a few hundred val examples) go to the lower val loss
            if "val" in splits and not math.isnan(metrics["val_loss"]) and (
                    selected is None or (metrics["val_acc"], -metrics["val_loss"]) >
                    (selected["val_acc"], -selected["val_loss"])):
                selected = {"step": step, "val_acc": metrics["val_acc"], "val_loss": metrics["val_loss"],
                            "eval_acc": metrics["eval_acc"], "train_acc": metrics["train_acc"]}
                selected_state = model.trained_state()
            if config.get("verbose", True):
                v = f"  val_acc {metrics['val_acc']:.3f}" if "val" in splits else ""
                print(f"[{config['model']}] step {step:5d}  train_acc {metrics['train_acc']:.3f}{v}  "
                      f"eval_acc {metrics['eval_acc']:.3f}  eval_loss {metrics['eval_loss']:.4f}")
            model.train()
            if step >= total:
                break

    result = {"config": config, "params": params, "best": best, "final": history[-1], "selected": selected,
              "history": history, "train_seconds": round(time.time() - t0, 2)}
    out_dir = config.get("output_dir")
    if out_dir:
        stem = f"{config.get('run_name', config['model'])}_n{config.get('n_train')}_s{config.get('seed', 0)}"
        save_json(result, os.path.join(out_dir, stem + ".json"))
        # Save only the trained weights (head, plus unfrozen backbone blocks); diagnose.py
        # reloads them. With a validation set these are the selected (best-val) checkpoint.
        torch.save(selected_state or model.trained_state(), os.path.join(out_dir, stem + ".pt"))
        result["weights_path"] = os.path.join(out_dir, stem + ".pt")
    return result


if __name__ == "__main__":
    res = run(cli(__doc__))
    print(json.dumps({"params": res["params"], "selected": res["selected"],
                      "final_eval_acc": res["final"]["eval_acc"]}, indent=2))
