import argparse
import json
import os
import random
import re
import sys

import numpy as np
import torch
import yaml


class _Loader(yaml.SafeLoader):
    """SafeLoader that reads 1e-3 as a float. PyYAML follows YAML 1.1, where a float needs
    a dot (1.0e-3), so ``lr: 1e-3`` or ``--set lr=1e-3`` would otherwise be the string
    '1e-3' and crash the optimizer (or, worse, compare as a string)."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*)(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"))


def parse_yaml(text):
    """YAML text (a file's contents or one --set / --tune value) -> Python value."""
    return yaml.load(text, Loader=_Loader)


def load_config(path=None, overrides=()):
    """Load a YAML config and apply ``key=value`` overrides (values parsed as YAML,
    dotted keys allowed: dataset.name=imdb)."""
    config = {}
    if path:
        with open(path, encoding="utf-8") as f:
            config = parse_yaml(f) or {}
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got '{item}'")
        key, value = item.split("=", 1)
        node = config
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = parse_yaml(value)
    return config


def cli(description):
    console_safe()
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", help="YAML config file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = p.parse_args()
    config = load_config(args.config, args.set)
    report_device(config)
    return config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(config):
    if config.get("torch_device"):
        return torch.device(config["torch_device"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def report_device(config):
    """Say once which device the runs will use: on Windows, ``pip install torch`` gives a
    CPU-only build, and everything then runs (slowly) on the CPU without complaint."""
    device = pick_device(config)
    if device.type == "cuda":
        print(f"device: {device} ({torch.cuda.get_device_name(device)})", flush=True)
    elif config.get("torch_device"):
        print(f"device: {device}", flush=True)
    else:
        why = ("this PyTorch build has no CUDA support (install a CUDA build, see the README)"
               if torch.version.cuda is None else "PyTorch sees no CUDA device")
        print(f"device: cpu - {why}", flush=True)
    return device


def param_groups(model, lr, mixer_lr=None, weight_decay=0.0):
    """Two learning rates: one for the mixer (circuit weights *or* its classical
    stand-in), one for everything else (compressor, output layer, adapters).

    Every mixer gets the same rule, so a quantum-vs-classical comparison is not
    confounded by the circuit alone getting a 10x larger learning rate.
    """
    m, c = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (m if ".mixer." in f".{n}" else c).append(p)
    groups = [{"params": c, "lr": lr, "weight_decay": weight_decay}]
    if m:
        groups.append({"params": m, "lr": mixer_lr or lr, "weight_decay": 0.0})
    return groups


def mixer_lr(config):
    """``mixer_lr`` (``quantum_lr`` is accepted as the old name)."""
    return config.get("mixer_lr", config.get("quantum_lr"))


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def run_stem(config):
    """File name, without extension, of a run's saved result and weights:
    ``<run_name>_n<n_train>_s<seed>`` (run_name defaults to the model name)."""
    return f"{config.get('run_name') or config['model']}_n{config.get('n_train')}_s{config.get('seed', 0)}"


def save_run(result, config, weights=None):
    """Save a run to ``output_dir`` (nothing without one): the result as ``<stem>.json`` and,
    if given, the trained weights as ``<stem>.pt`` (recorded in ``result["weights_path"]``,
    not in the JSON)."""
    out_dir = config.get("output_dir")
    if not out_dir:
        return
    path = os.path.join(out_dir, run_stem(config))
    save_json(result, path + ".json")
    if weights is not None:
        torch.save(weights, path + ".pt")
        result["weights_path"] = path + ".pt"


def console_safe():
    """Print what the console can encode instead of crashing: on Windows, Python
    writes to Git Bash or a redirected stdout in cp1252, which has no Δ, −, ρ."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
