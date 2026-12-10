"""Datasets: Hugging Face text classification / LM corpora, plus an offline
synthetic option so tests and smoke runs need no downloads."""
import random

import torch


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def balanced_subsample(labels, n_total, seed):
    """Indices of a class-balanced subsample of size ~n_total (None = all)."""
    if n_total is None:
        return list(range(len(labels)))
    rng = random.Random(seed)
    by_class = {}
    for i, y in enumerate(labels):
        by_class.setdefault(int(y), []).append(i)
    per_class = max(1, n_total // len(by_class))
    idx = []
    for ids in by_class.values():
        rng.shuffle(ids)
        idx.extend(ids[:per_class])
    rng.shuffle(idx)
    return idx


def disjoint_val(labels, train_idx, n_val, seed):
    """Class-balanced validation indices drawn from the training split, disjoint
    from the training subset. Used for model/LR selection so the reported eval
    split is never looked at during selection."""
    taken = set(train_idx)
    rest = [i for i in range(len(labels)) if i not in taken]
    sub = balanced_subsample([labels[i] for i in rest], n_val, seed + 100_003)
    return [rest[j] for j in sub]


def load_classification(config, tokenizer=None):
    """Return dict(train=(input_ids, attention_mask, labels), eval=(...), n_classes)
    plus ``val`` (same format) when ``n_val`` is set."""
    if config.get("synthetic"):
        spec = dict(config["synthetic"])
        if config.get("n_train"):
            spec["n_train"] = config["n_train"]
        spec.setdefault("n_val", config.get("n_val"))
        return _synthetic_classification(spec, config.get("seed", 0))

    from datasets import load_dataset

    d = config.get("dataset", {})
    ds = load_dataset(d.get("name", "stanfordnlp/sst2"), d.get("subset"))
    text_f, label_f = d.get("text_field", "sentence"), d.get("label_field", "label")
    out = {}
    seed = config.get("seed", 0)
    train_split, eval_split = d.get("train_split", "train"), d.get("eval_split", "validation")
    train_labels = ds[train_split][label_f]
    train_idx = balanced_subsample(train_labels, config.get("n_train"), seed)
    splits = [("train", train_split, train_idx),
              ("eval", eval_split, balanced_subsample(ds[eval_split][label_f], config.get("n_eval"), 0))]
    if config.get("n_val"):
        splits.append(("val", train_split, disjoint_val(train_labels, train_idx, config["n_val"], seed)))
    for split_key, split, idx in splits:
        part = ds[split].select(idx)
        enc = tokenizer(part[text_f], padding="max_length", truncation=True,
                        max_length=config.get("max_length", 64), return_tensors="pt")
        out[split_key] = (enc["input_ids"], enc["attention_mask"], torch.tensor(part[label_f]))
    out["n_classes"] = len(set(ds[d.get("train_split", "train")][label_f]))
    return out


def _synthetic_classification(spec, seed):
    """Label = whether token 1 appears in the sequence. Learnable, offline."""
    g = torch.Generator().manual_seed(seed)
    vocab, T = spec.get("vocab_size", 100), spec.get("seq_len", 16)

    def make(n):
        ids = torch.randint(2, vocab, (n, T), generator=g)
        labels = torch.randint(0, 2, (n,), generator=g)
        pos = torch.randint(0, T, (n,), generator=g)
        ids[labels == 1, pos[labels == 1]] = 1
        return ids, torch.ones_like(ids), labels

    out = {"train": make(spec.get("n_train", 64)), "eval": make(spec.get("n_eval", 64)), "n_classes": 2}
    if spec.get("n_val"):
        out["val"] = make(spec["n_val"])
    return out


# ---------------------------------------------------------------------------
# Language modelling
# ---------------------------------------------------------------------------
def load_lm_blocks(config, tokenizer=None):
    """Return dict(train=LongTensor[N, block], eval=LongTensor[M, block])."""
    block = config.get("block_size", 128)
    if config.get("synthetic"):
        s = config["synthetic"]
        g = torch.Generator().manual_seed(config.get("seed", 0))
        base = torch.randint(0, s.get("vocab_size", 100), (block,), generator=g)
        def make(n):  # a repeated pattern with noise, so loss can drop quickly
            x = base.repeat(n, 1)
            noise = torch.rand(x.shape, generator=g) < 0.1
            x[noise] = torch.randint(0, s.get("vocab_size", 100), (int(noise.sum()),), generator=g)
            return x
        return {"train": make(s.get("n_train", 32)), "eval": make(s.get("n_eval", 8))}

    if config.get("text_file"):
        with open(config["text_file"], encoding="utf-8") as f:
            text = f.read()
        split = int(0.95 * len(text))
        texts = {"train": text[:split], "eval": text[split:]}
    else:
        from datasets import load_dataset
        d = config.get("dataset", {})
        ds = load_dataset(d.get("name", "Salesforce/wikitext"), d.get("subset", "wikitext-2-raw-v1"))
        field = d.get("text_field", "text")
        texts = {"train": "\n".join(ds[d.get("train_split", "train")][field]),
                 "eval": "\n".join(ds[d.get("eval_split", "validation")][field])}

    out = {}
    limits = {"train": config.get("max_train_blocks"), "eval": config.get("max_eval_blocks", 64)}
    for k, text in texts.items():
        ids = tokenizer(text, return_tensors="pt")["input_ids"][0]
        n = len(ids) // block
        blocks = ids[: n * block].view(n, block)
        if limits[k]:
            blocks = blocks[: limits[k]]
        out[k] = blocks
    return out
