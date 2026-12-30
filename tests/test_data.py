"""Data: validation and training splits (disjoint, nested across sizes), synthetic data,
LM blocks, tokenizer padding."""
import torch


def test_disjoint_val_split():
    """Validation indices come from the train split, class-balanced and disjoint from the
    training subset, so model / LR selection never looks at the reported eval split."""
    from data import train_val_indices
    labels = [i % 2 for i in range(500)]
    tr, va = train_val_indices(labels, 64, 40, seed=3)
    assert len(tr) == 64 and len(va) == 40 and not set(tr) & set(va)
    assert sum(labels[i] for i in va) == 20 and sum(labels[i] for i in tr) == 32


def test_training_subsets_are_nested_across_sizes():
    """For a seed: training subsets nested across sizes, one validation set for all of them
    (disjoint from every subset), and different seeds draw different data."""
    import random
    from data import balanced_subsample, train_val_indices
    rng = random.Random(1)
    labels = [rng.randint(0, 1) for _ in range(2000)]
    for seed in range(3):
        sets = [set(balanced_subsample(labels, n, seed)) for n in (16, 32, 128, 1024)]
        assert all(a < b for a, b in zip(sets, sets[1:]))
        split = [train_val_indices(labels, n, 200, seed) for n in (16, 32, 128, 1024, None)]
        trains, vals = [set(t) for t, _ in split], [tuple(sorted(v)) for _, v in split]
        assert all(a < b for a, b in zip(trains, trains[1:]))              # nested, up to all the rest
        assert len(set(vals)) == 1 and not trains[-1] & set(vals[0])       # same val at every size
        assert sum(labels[i] for i in vals[0]) == 100                      # class-balanced
    assert train_val_indices(labels, 16, 200, 0)[0] != train_val_indices(labels, 16, 200, 1)[0]


def test_synthetic_data_is_drawn_like_the_real_data():
    """Offline runs follow the study's protocol too: eval fixed, validation fixed across
    sizes, training sets nested across sizes (and different per seed)."""
    from data import load_classification, load_lm_blocks
    base = {"synthetic": {"n_eval": 40, "seq_len": 8, "vocab_size": 20}, "n_val": 24}
    a, b, c = (load_classification({**base, "n_train": n, "seed": sd}) for n, sd in ((16, 0), (100, 0), (16, 1)))
    assert torch.equal(a["train"][0], b["train"][0][:16]) and torch.equal(a["train"][2], b["train"][2][:16])
    assert len(b["train"][0]) == 100 and len(a["eval"][0]) == 40 and len(a["val"][0]) == 24
    assert torch.equal(a["val"][0], b["val"][0]) and torch.equal(a["eval"][0], b["eval"][0])
    assert torch.equal(a["eval"][0], c["eval"][0])
    assert not torch.equal(a["train"][0], c["train"][0]) and not torch.equal(a["val"][0], c["val"][0])
    ids, _, y = b["train"]
    assert torch.equal((ids == 1).any(1).long(), y)  # label = whether token 1 appears
    lm = {"synthetic": {"vocab_size": 50, "n_eval": 20}, "block_size": 12, "n_val": 18}
    x, z, w = (load_lm_blocks({**lm, "n_train": n, "seed": sd}) for n, sd in ((8, 0), (40, 0), (8, 1)))
    assert torch.equal(x["train"], z["train"][:8]) and not torch.equal(x["train"], w["train"])
    assert torch.equal(x["eval"], w["eval"]) and torch.equal(x["val"], w["val"]) and torch.equal(x["val"], z["val"])
    assert x["eval"].shape == (20, 12) and x["val"].shape == (18, 12) and z["train"].shape == (40, 12)


def test_all_training_data_with_a_validation_set(hf_assets):
    """n_train: null (all of it) with n_val: the validation set is carved out of the train split."""
    from data import load_classification, train_val_indices
    from models.backbone import load_tokenizer
    labels = [i % 2 for i in range(100)]
    for n_train in (None, 20):
        tr, va = train_val_indices(labels, n_train, 10, seed=0)
        assert len(va) == 10 and not set(tr) & set(va)
        assert len(tr) == (90 if n_train is None else 20)
    cfg = {"backbone": hf_assets["bert"], "dataset": {"name": hf_assets["sst2"]}, "max_length": 16, "n_val": 10}
    tok = load_tokenizer(cfg)
    n_all = len(load_classification({**cfg, "n_val": None}, tok)["train"][0])
    d = load_classification(cfg, tok)
    assert len(d["val"][0]) == 10 and len(d["train"][0]) == n_all - 10


def test_lm_blocks_low_data_split(tmp_path):
    from data import load_lm_blocks
    path = tmp_path / "corpus.txt"
    path.write_text("".join(chr(97 + i % 26) for i in range(20000)), encoding="utf-8")
    tok = lambda t, **kw: {"input_ids": torch.tensor([[ord(c) for c in t]])}  # noqa: E731
    cfg = {"text_file": str(path), "block_size": 16, "n_train": 10, "n_val": 4, "max_eval_blocks": 5,
           "use_cache": False}
    a, b = load_lm_blocks({**cfg, "seed": 0}, tok), load_lm_blocks({**cfg, "seed": 1}, tok)
    assert a["train"].shape == (10, 16) and a["val"].shape == (4, 16) and a["eval"].shape == (5, 16)
    assert not torch.equal(a["train"], b["train"])          # seeds see different subsets
    assert torch.equal(a["eval"], b["eval"]) and torch.equal(a["val"], b["val"])  # fixed across seeds


def test_tokenizer_pads_on_the_right_for_last_token_pooling(tmp_path):
    from tokenizers import Tokenizer, models as tk_models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from models.backbone import load_tokenizer, pool
    tk = Tokenizer(tk_models.WordLevel({"<pad>": 0, "<unk>": 1, "good": 2, "film": 3}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>",
                            padding_side="left").save_pretrained(tmp_path)
    tok = load_tokenizer({"backbone": str(tmp_path)})
    enc = tok(["good film", "film"], padding="max_length", max_length=4, return_tensors="pt")
    assert enc["input_ids"].tolist() == [[2, 3, 0, 0], [3, 0, 0, 0]]
    hidden = enc["input_ids"].unsqueeze(-1).float()  # "hidden state" = token id, to read the pick
    assert pool(hidden, enc["attention_mask"], "last").squeeze(-1).tolist() == [3.0, 3.0]
