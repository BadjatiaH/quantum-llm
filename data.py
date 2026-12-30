"""Datasets: Hugging Face text classification / LM corpora, plus an offline
synthetic option so tests and smoke runs need no downloads."""
import hashlib
import random

import torch


def _stream(*key):
    """A generator of its own for ``key`` (hashed: no two keys share a stream)."""
    h = hashlib.sha256(repr(key).encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(h[:8], "little") >> 1)


def _chunked(n, key, make_chunk, size=64):
    """``n`` rows made in chunks of ``size``, chunk c from stream (*key, c): the first k rows
    are the same for every n >= k, so sets drawn this way are nested across sizes."""
    chunks = [make_chunk(size, _stream(*key, c)) for c in range(max(1, -(-n // size)))]
    return [torch.cat(parts)[:n] for parts in zip(*chunks)]


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def balanced_subsample(labels, n_total, seed):
    """Indices of a class-balanced subsample of size ~n_total (None = all)."""
    if n_total is None:
        return list(range(len(labels)))
    if not len(labels):
        raise ValueError("no examples left to sample from")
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


def train_val_indices(labels, n_train, n_val, seed):
    """(train indices, validation indices or None), disjoint.

    The validation set is drawn first, from the whole split, so for a seed it is the same
    at every ``n_train``; the training subset is then drawn from the rest (``None``: all of
    it), and stays nested across sizes. A learning curve then changes only the training
    data, not the examples checkpoints and hyperparameters are selected on."""
    if not n_val:
        return balanced_subsample(labels, n_train, seed), None
    val_idx = balanced_subsample(labels, n_val, seed + 100_003)
    taken = set(val_idx)
    rest = [i for i in range(len(labels)) if i not in taken]
    if n_train is None:
        return rest, val_idx
    sub = balanced_subsample([labels[i] for i in rest], n_train, seed)
    return [rest[j] for j in sub], val_idx


def _column(split, name):
    """One column as a plain list. ``datasets`` >= 4 returns a lazy ``Column``
    object, which tokenizers reject and which is slow to iterate row by row."""
    col = split[name]
    return col if isinstance(col, list) else col[:]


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
    train_labels = _column(ds[train_split], label_f)
    train_idx, val_idx = train_val_indices(train_labels, config.get("n_train"), config.get("n_val"), seed)
    splits = [("train", train_split, train_idx),
              ("eval", eval_split, balanced_subsample(_column(ds[eval_split], label_f), config.get("n_eval"), 0))]
    if val_idx is not None:
        splits.append(("val", train_split, val_idx))
    for split_key, split, idx in splits:
        part = ds[split].select(idx)
        enc = tokenizer(_column(part, text_f), padding="max_length", truncation=True,
                        max_length=config.get("max_length", 64), return_tensors="pt")
        out[split_key] = (enc["input_ids"], enc["attention_mask"], torch.tensor(_column(part, label_f)))
    out["n_classes"] = len(set(train_labels))
    return out


def _synthetic_classification(spec, seed):
    """Label = whether token 1 appears in the sequence. Learnable, offline. Drawn like the
    real data: the eval set is the same for every seed and size, the validation set for
    every size, and training sets are nested across sizes."""
    vocab, T = spec.get("vocab_size", 100), spec.get("seq_len", 16)

    def chunk(n, g):
        ids = torch.randint(2, vocab, (n, T), generator=g)
        labels = torch.randint(0, 2, (n,), generator=g)
        pos = torch.randint(0, T, (n,), generator=g)
        ids[labels == 1, pos[labels == 1]] = 1
        return ids, labels

    def make(n, *key):
        ids, labels = _chunked(n, ("synthetic", vocab, T) + key, chunk)
        return ids, torch.ones_like(ids), labels

    out = {"train": make(spec.get("n_train", 64), "train", seed), "eval": make(spec.get("n_eval", 64), "eval"),
           "n_classes": 2}
    if spec.get("n_val"):
        out["val"] = make(spec["n_val"], "val", seed)
    return out


# ---------------------------------------------------------------------------
# Language modelling
# ---------------------------------------------------------------------------
def load_lm_blocks(config, tokenizer=None):
    """Return dict(train=LongTensor[N, block], eval=..., val=... if available).

    Low-data control: ``n_train`` training blocks (alias ``max_train_blocks``) are
    drawn at random from all training blocks with ``seed``, so each seed sees a
    different subset (as in the classification sweep). ``n_val`` validation
    blocks (used for checkpoint / hyperparameter selection) and
    ``max_eval_blocks`` eval blocks are fixed across seeds. With a HF dataset the
    splits are its train / validation / test (wikitext has all three); with
    ``text_file`` the text is cut 90 / 5 / 5.
    """
    block = config.get("block_size", 128)
    seed = config.get("seed", 0)
    n_train = config.get("n_train") or config.get("max_train_blocks")
    n_val, n_eval = config.get("n_val"), config.get("max_eval_blocks", 64)

    if config.get("synthetic"):  # drawn like the real blocks: one corpus, eval and val fixed,
        s = config["synthetic"]   # the training blocks of a seed nested across sizes
        vocab = s.get("vocab_size", 100)
        key = ("synthetic-lm", vocab, block)
        base = torch.randint(0, vocab, (block,), generator=_stream(*key, "pattern"))

        def chunk(n, g):  # a repeated pattern with noise, so loss can drop quickly
            x = base.repeat(n, 1)
            noise = torch.rand(x.shape, generator=g) < 0.1
            x[noise] = torch.randint(0, vocab, (int(noise.sum()),), generator=g)
            return (x,)

        def make(n, *k):
            return _chunked(n, key + k, chunk, size=16)[0]
        out = {"train": make(n_train or s.get("n_train", 32), "train", seed), "eval": make(s.get("n_eval", 8), "eval")}
        if n_val:
            out["val"] = make(n_val, "val")
        return out

    ids = _lm_token_ids(config, tokenizer)
    out = {}
    for k, limit in (("train", None), ("val", n_val), ("eval", n_eval)):
        if k not in ids or (k == "val" and not n_val):
            continue
        n = len(ids[k]) // block
        blocks = ids[k][: n * block].view(n, block)
        if k == "train" and n_train:
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[: n_train]
            blocks = blocks[perm.sort().values]
        elif limit:
            blocks = blocks[:limit]
        out[k] = blocks
    return out


def _lm_token_ids(config, tokenizer):
    """Token ids per split, cached on disk (tokenizing wikitext every run is slow)."""
    import hashlib
    import json
    import os
    d = config.get("dataset", {})
    src = config.get("text_file")
    if src:  # an edited corpus must not reuse stale token ids
        st = os.stat(src)
        src = [os.path.abspath(src), st.st_size, int(st.st_mtime)]
    key = json.dumps({"tok": config.get("tokenizer") or config.get("backbone"), "file": src,
                      "d": d}, sort_keys=True, default=str)
    path = os.path.join(config.get("token_cache_dir", "cache/lm_tokens"),
                        hashlib.sha1(key.encode()).hexdigest()[:16] + ".pt")
    if config.get("use_cache", True) and os.path.exists(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    if config.get("text_file"):
        with open(config["text_file"], encoding="utf-8") as f:
            text = f.read()
        a, b = int(0.90 * len(text)), int(0.95 * len(text))
        texts = {"train": text[:a], "val": text[a:b], "eval": text[b:]}
    else:
        from datasets import load_dataset
        ds = load_dataset(d.get("name", "Salesforce/wikitext"), d.get("subset", "wikitext-2-raw-v1"))
        field = d.get("text_field", "text")
        names = {"train": d.get("train_split", "train"), "val": d.get("val_split", "validation"),
                 "eval": d.get("eval_split", "test")}
        texts = {k: "\n".join(_column(ds[v], field)) for k, v in names.items() if v in ds}
    # verbose=False: the corpus is longer than the model's context on purpose (it is cut
    # into blocks afterwards), so the tokenizer's "indexing errors" warning does not apply.
    ids = {k: tokenizer(t, return_tensors="pt", verbose=False)["input_ids"][0] for k, t in texts.items()}
    if config.get("use_cache", True):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(ids, path)
    return ids
