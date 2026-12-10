"""Fine-tune a classification head on a frozen open-source encoder.

    python train_classifier.py --config configs/sst2_quantum_head.yaml
    python train_classifier.py --config configs/sst2_quantum_head.yaml --set n_train=64 circuit=qbnet_circuit

With a frozen backbone (the default) sentence embeddings are computed once and
cached on disk, so head training is fast and a sweep over heads reuses them.
"""
import hashlib
import json
import os
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import load_classification
from models import count_parameters, get_model
from utils import cli, param_groups, pick_device, save_json, set_seed


@torch.no_grad()
def encode_all(model, ids, mask, device, batch_size=64):
    model.eval()
    feats = [model.encode(ids[i:i + batch_size].to(device), mask[i:i + batch_size].to(device)).cpu()
             for i in range(0, len(ids), batch_size)]
    return torch.cat(feats)


def _cache_key(config, split):
    keys = ("backbone", "random_backbone", "dataset", "synthetic", "max_length", "pooling",
            "n_train", "n_eval", "seed")
    blob = json.dumps({k: config.get(k) for k in keys} | {"split": split}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def get_features(model, data, config, device):
    cache_dir = config.get("cache_dir", "cache/embeddings")
    out = {}
    for split in ("train", "eval"):
        path = os.path.join(cache_dir, _cache_key(config, split) + ".pt")
        if config.get("use_cache", True) and os.path.exists(path):
            out[split] = torch.load(path)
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


def run(config):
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
    if cached:
        feats = get_features(model, data, config, device)
        train_ds = TensorDataset(feats["train"], data["train"][2])
        eval_ds = TensorDataset(feats["eval"], data["eval"][2])
        fn = model.head
    else:
        train_ds = TensorDataset(*data["train"])
        eval_ds = TensorDataset(*data["eval"])
        fn = model

    bs = config.get("batch_size", 16)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=config.get("eval_batch_size", 64))

    opt = torch.optim.AdamW(param_groups(model, config.get("lr", 1e-3), config.get("quantum_lr"),
                                         config.get("weight_decay", 0.01)))
    history, best = [], {"acc": -1.0}
    t0 = time.time()
    for epoch in range(1, config.get("epochs", 20) + 1):
        model.train()
        if cached:
            model.backbone.eval()
        for *xs, y in train_loader:
            loss = nn.functional.cross_entropy(fn(*[x.to(device) for x in xs]), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        metrics = {"epoch": epoch, **{f"eval_{k}": v for k, v in evaluate(fn, eval_loader, device).items()},
                   **{f"train_{k}": v for k, v in evaluate(fn, train_loader, device).items()}}
        history.append(metrics)
        if metrics["eval_acc"] > best["acc"]:
            best = {"acc": metrics["eval_acc"], "epoch": epoch}
        if config.get("verbose", True):
            print(f"[{config['model']}] epoch {epoch:3d}  train_acc {metrics['train_acc']:.3f}  "
                  f"eval_acc {metrics['eval_acc']:.3f}  eval_loss {metrics['eval_loss']:.4f}")

    result = {"config": config, "params": params, "best": best, "final": history[-1],
              "history": history, "train_seconds": round(time.time() - t0, 2)}
    out_dir = config.get("output_dir")
    if out_dir:
        stem = f"{config.get('run_name', config['model'])}_n{config.get('n_train')}_s{config.get('seed', 0)}"
        save_json(result, os.path.join(out_dir, stem + ".json"))
        # Save only the trained (non-backbone) weights; diagnose.py reloads them.
        head_state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}
        torch.save(head_state, os.path.join(out_dir, stem + ".pt"))
        result["weights_path"] = os.path.join(out_dir, stem + ".pt")
    return result


if __name__ == "__main__":
    res = run(cli(__doc__))
    print(json.dumps({"params": res["params"], "best": res["best"], "final_eval_acc": res["final"]["eval_acc"]}, indent=2))
