"""Train per-token quantum (or classical) adapters inside a frozen causal LM.

    python train_lm.py --config configs/smollm_quantum_adapter.yaml
    python train_lm.py --config configs/smollm_quantum_adapter.yaml --set mixer=mlp

Reports eval perplexity before training (which equals the base model's, since
adapters are zero-gated) and after, plus a sample generation.
"""
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

from data import load_lm_blocks
from models import count_parameters, get_model
from utils import cli, mixer_lr, param_groups, pick_device, save_json, set_seed


@torch.no_grad()
def perplexity(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for (x,) in loader:
        x = x.to(device)
        total += model(x, labels=x).loss.item() * len(x)
        n += len(x)
    return math.exp(total / n)


def run(config):
    set_seed(config.get("seed", 0))
    device = pick_device(config)
    tokenizer = None
    if not config.get("synthetic"):
        from models.backbone import load_tokenizer
        tokenizer = load_tokenizer(config)

    blocks = load_lm_blocks(config, tokenizer)
    bs = config.get("batch_size", 4)
    train_loader = DataLoader(TensorDataset(blocks["train"]), batch_size=bs, shuffle=True)
    eval_loader = DataLoader(TensorDataset(blocks["eval"]), batch_size=bs)

    model = get_model(config).to(device)
    params = count_parameters(model)
    print(f"[{config['model']}] adapted layers {model.adapted_indices}  params {params}")

    ppl_before = perplexity(model, eval_loader, device)
    print(f"eval perplexity before: {ppl_before:.3f}")

    opt = torch.optim.AdamW(param_groups(model, config.get("lr", 1e-3), mixer_lr(config),
                                         config.get("weight_decay", 0.0)))
    max_steps, step, t0 = config.get("max_steps", 200), 0, time.time()
    log_every = config.get("log_every", 10)
    while step < max_steps:
        model.train()
        for (x,) in train_loader:
            x = x.to(device)
            loss = model(x, labels=x).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("grad_clip", 1.0))
            opt.step()
            step += 1
            if step % log_every == 0:
                print(f"step {step:5d}  loss {loss.item():.4f}  {time.time() - t0:.1f}s")
            if step >= max_steps:
                break

    ppl_after = perplexity(model, eval_loader, device)
    print(f"eval perplexity after:  {ppl_after:.3f}")

    sample = None
    if tokenizer is not None and config.get("prompt"):
        enc = tokenizer(config["prompt"], return_tensors="pt").to(device)
        out = model.generate(**enc, max_new_tokens=config.get("max_new_tokens", 40),
                             do_sample=False, pad_token_id=tokenizer.pad_token_id)
        sample = tokenizer.decode(out[0], skip_special_tokens=True)
        print("sample:", sample)

    result = {"config": config, "params": params, "ppl_before": ppl_before, "ppl_after": ppl_after,
              "steps": step, "train_seconds": round(time.time() - t0, 2), "sample": sample}
    if config.get("output_dir"):
        save_json(result, os.path.join(config["output_dir"], f"{config['model']}_s{config.get('seed', 0)}.json"))
        if config.get("save_adapters", True):
            torch.save(model.adapters.state_dict(), os.path.join(config["output_dir"], f"{config['model']}_adapters.pt"))
    return result


if __name__ == "__main__":
    res = run(cli(__doc__))
    print(json.dumps({k: res[k] for k in ("params", "ppl_before", "ppl_after", "train_seconds")}, indent=2))
