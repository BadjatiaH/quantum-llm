"""Train per-token quantum (or classical) adapters inside a frozen causal LM.

    python train_lm.py --config configs/poc_lm.yaml --set model=quantum_adapter_lm n_train=32
    python train_lm.py --config configs/smollm_quantum_adapter.yaml --set model=mlp_adapter_lm

Same protocol as train_classifier.py, so the two are comparable:
  - ``steps`` optimizer steps for every training-set size (``n_train`` blocks)
  - ``n_val`` validation blocks for checkpoint selection; the eval blocks are
    used for nothing but the reported number (``selected.eval_loss``)
  - ``mixer_lr`` for every mixer, and the same explicit penalties (``mixer_l2``,
    ``fourier_spectral``)

Metric: mean token cross-entropy (nats/token); perplexity = exp(loss).
``base`` is the frozen model's loss (adapter gates at zero); with the default
``gate_init: 0`` it is also the loss at step 0.
"""
import contextlib
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

from data import load_lm_blocks
from models import count_parameters, get_model, model_name
from utils import cli, mixer_lr, param_groups, pick_device, save_json, set_seed


@torch.no_grad()
def mean_loss(model, loader, device):
    """Mean token cross-entropy over a loader of equal-length blocks."""
    model.eval()
    total, n = 0.0, 0
    for (x,) in loader:
        x = x.to(device)
        total += model(x, labels=x).loss.item() * len(x)
        n += len(x)
    return total / n


def perplexity(model, loader, device):
    return math.exp(mean_loss(model, loader, device))


@contextlib.contextmanager
def adapters_off(model):
    """The frozen base model: every adapter's gate at zero (its block returns its input
    exactly), whatever ``gate_init``; the gates are restored on exit."""
    gates = [a.gate for a in getattr(model, "adapters", []) if hasattr(a, "gate")]
    saved = [g.detach().clone() for g in gates]
    with torch.no_grad():
        for g in gates:
            g.zero_()
    try:
        yield model
    finally:
        with torch.no_grad():
            for g, v in zip(gates, saved):
                g.copy_(v)


def run(config):
    config = dict(config)
    model_name(config)  # fail before any data is loaded
    set_seed(config.get("seed", 0))
    device = pick_device(config)
    tokenizer = None
    if not config.get("synthetic"):
        from models.backbone import load_tokenizer
        tokenizer = load_tokenizer(config)

    blocks = load_lm_blocks(config, tokenizer)
    bs, ebs = config.get("batch_size", 4), config.get("eval_batch_size", 8)
    # its own generator: every adapter at a (size, seed) sees the same batches in the same order
    order = torch.Generator().manual_seed(config.get("seed", 0))
    train_loader = DataLoader(TensorDataset(blocks["train"]), batch_size=bs, shuffle=True, generator=order)
    # train loss is measured on (a fixed subset of) the training blocks, for the generalisation gap
    n_tr = min(len(blocks["train"]), config.get("max_train_eval_blocks", 64))
    loaders = {"train": DataLoader(TensorDataset(blocks["train"][:n_tr]), batch_size=ebs),
               "eval": DataLoader(TensorDataset(blocks["eval"]), batch_size=ebs)}
    if "val" in blocks:
        loaders["val"] = DataLoader(TensorDataset(blocks["val"]), batch_size=ebs)

    model = get_model(config).to(device)
    config = {**config, **getattr(model, "config", {})}
    params = count_parameters(model)
    verbose = config.get("verbose", True)
    if verbose:
        print(f"[{config['model']}] adapted layers {model.adapted_indices}  params {params}  "
              f"train blocks {len(blocks['train'])}")

    with adapters_off(model):  # the base model, also when gate_init is not zero
        base = {f"{k}_loss": mean_loss(model, l, device) for k, l in loaders.items() if k != "train"}
    if verbose:
        print("base model: " + "  ".join(f"{k} {v:.4f} (ppl {math.exp(v):.2f})" for k, v in base.items()))

    opt = torch.optim.AdamW(param_groups(model, config.get("lr", 1e-3), mixer_lr(config),
                                         config.get("weight_decay", 0.0)))
    total = config.get("steps") or config.get("max_steps", 200)
    if total < 1:
        raise ValueError("steps must be >= 1 (the base model's loss is reported as `base` in every run)")
    eval_every = config.get("eval_every") or max(1, total // 10)
    history, best, selected, selected_state = [], {"loss": float("inf")}, None, None
    step, t0 = 0, time.time()
    while step < total:
        model.train()
        for (x,) in train_loader:
            x = x.to(device)
            loss = model(x, labels=x).loss
            reg = model.penalty()
            if reg is not None:
                loss = loss + reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("grad_clip", 1.0))
            opt.step()
            step += 1
            if step % eval_every and step != total:
                continue
            m = {"step": step, **{f"{k}_loss": mean_loss(model, l, device) for k, l in loaders.items()}}
            history.append(m)
            if m["eval_loss"] < best["loss"]:
                best = {"loss": m["eval_loss"], "step": step}
            if "val_loss" in m and not math.isnan(m["val_loss"]) and (
                    selected is None or m["val_loss"] <= selected["val_loss"]):
                selected = {"step": step, "val_loss": m["val_loss"], "eval_loss": m["eval_loss"],
                            "train_loss": m["train_loss"]}
                selected_state = model.trained_state()
            if verbose:
                v = f"  val {m['val_loss']:.4f}" if "val_loss" in m else ""
                print(f"step {step:5d}  train {m['train_loss']:.4f}{v}  eval {m['eval_loss']:.4f} "
                      f"(ppl {math.exp(m['eval_loss']):.2f})  {time.time() - t0:.0f}s")
            model.train()
            if step >= total:
                break

    if selected_state is not None:  # report and save the best-validation checkpoint
        model.load_trained_state(selected_state)

    model.eval()
    sample = None
    if tokenizer is not None and config.get("prompt"):
        enc = tokenizer(config["prompt"], return_tensors="pt").to(device)
        out = model.generate(**enc, max_new_tokens=config.get("max_new_tokens", 40),
                             do_sample=False, pad_token_id=tokenizer.pad_token_id)
        sample = tokenizer.decode(out[0], skip_special_tokens=True)
        if verbose:
            print("sample:", sample)

    result = {"task": "lm", "config": config, "params": params, "base": base, "best": best,
              "final": history[-1], "selected": selected, "history": history, "steps": step,
              "train_seconds": round(time.time() - t0, 2), "sample": sample,
              "train_blocks": len(blocks["train"]), "train_tokens": int(blocks["train"].numel())}
    if config.get("output_dir"):
        stem = f"{config.get('run_name', config['model'])}_n{config.get('n_train')}_s{config.get('seed', 0)}"
        save_json(result, os.path.join(config["output_dir"], stem + ".json"))
        result["weights_path"] = os.path.join(config["output_dir"], stem + ".pt")
        torch.save(selected_state or model.trained_state(), result["weights_path"])
    return result


if __name__ == "__main__":
    res = run(cli(__doc__))
    sel = res["selected"] or res["final"]
    print(json.dumps({"params": res["params"], "base": res["base"], "selected": sel,
                      "eval_ppl": {"base": math.exp(res["base"]["eval_loss"]), "adapted": math.exp(sel["eval_loss"])},
                      "train_seconds": res["train_seconds"]}, indent=2))
