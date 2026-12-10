import argparse
import json
import os
import random

import numpy as np
import torch
import yaml


def load_config(path=None, overrides=()):
    """Load a YAML config and apply ``key=value`` overrides (values parsed as YAML,
    dotted keys allowed: dataset.name=imdb)."""
    config = {}
    if path:
        with open(path) as f:
            config = yaml.safe_load(f) or {}
    for item in overrides:
        key, value = item.split("=", 1)
        node = config
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return config


def cli(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", help="YAML config file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = p.parse_args()
    return load_config(args.config, args.set)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(config):
    if config.get("torch_device"):
        return torch.device(config["torch_device"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def param_groups(model, lr, quantum_lr=None, weight_decay=0.0):
    """Separate learning rate for circuit weights (they often want a larger one)."""
    q, c = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (q if "mixer.weights" in n else c).append(p)
    groups = [{"params": c, "lr": lr, "weight_decay": weight_decay}]
    if q:
        groups.append({"params": q, "lr": quantum_lr or lr, "weight_decay": 0.0})
    return groups


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
