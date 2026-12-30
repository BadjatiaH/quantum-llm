"""Shared test setup: the repository and scripts/ on the import path, and local stand-ins
for the Hugging Face hub (``hf_assets``) for the tests of the real loading path."""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]


@pytest.fixture(scope="session")
def hf_assets(tmp_path_factory):
    """Local stand-ins for the hub: a BPE tokenizer, tiny BERT / Llama checkpoints
    saved with save_pretrained, and SST-2 / WikiText-shaped parquet datasets."""
    from datasets import Dataset
    from tokenizers import Tokenizer, decoders, pre_tokenizers, processors, trainers
    from tokenizers import models as tok_models
    from transformers import BertConfig, BertModel, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("hf")
    pos, neg, neu = "good great fine".split(), "bad dull awful".split(), "the a film plot was it".split()
    sents = {}
    for split, n in (("train", 120), ("validation", 40)):
        labels = [i % 2 for i in range(n)]
        sents[split] = [" ".join([neu[(i * 7 + j) % 6] for j in range(5)] + [(pos if y else neg)[i % 3]])
                        for i, y in enumerate(labels)]
        os.makedirs(root / "sst2", exist_ok=True)
        Dataset.from_dict({"sentence": sents[split], "label": labels}).to_parquet(
            str(root / "sst2" / f"{split}-00000-of-00001.parquet"))
    lines = [" ".join(neu[(i + j) % 6] for j in range(12)) + " .\n" for i in range(300)]
    os.makedirs(root / "wiki", exist_ok=True)
    for split in ("train", "validation", "test"):
        Dataset.from_dict({"text": lines}).to_parquet(str(root / "wiki" / f"{split}-00000-of-00001.parquet"))

    def bpe(special):
        t = Tokenizer(tok_models.BPE(unk_token=special[0]))
        t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
        t.train_from_iterator(sents["train"] + lines, trainers.BpeTrainer(
            vocab_size=300, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        return t

    t = bpe(["[UNK]", "[PAD]", "[CLS]", "[SEP]"])
    t.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", t.token_to_id("[CLS]")), ("[SEP]", t.token_to_id("[SEP]"))])
    enc = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                  sep_token="[SEP]")
    dec = PreTrainedTokenizerFast(tokenizer_object=bpe(["<|endoftext|>"]), bos_token="<|endoftext|>",
                                  eos_token="<|endoftext|>")  # no pad token, like SmolLM2
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=len(enc), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=64)).save_pretrained(root / "bert")
    enc.save_pretrained(root / "bert")
    # saved in bfloat16, like SmolLM2: loading must still give float32 unless torch_dtype says otherwise
    LlamaForCausalLM(LlamaConfig(vocab_size=len(dec), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                 num_attention_heads=4, num_key_value_heads=2, bos_token_id=dec.bos_token_id,
                                 eos_token_id=dec.eos_token_id)).to(torch.bfloat16).save_pretrained(root / "llama")
    dec.save_pretrained(root / "llama")
    return {k: str(root / k) for k in ("sst2", "wiki", "bert", "llama")}
