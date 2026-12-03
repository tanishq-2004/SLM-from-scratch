"""Byte-level BPE tokenizer helpers."""
from __future__ import annotations
import json
import os
from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

def train_bpe_tokenizer(texts, vocab_size, save_path):
    if vocab_size < len(SPECIAL_TOKENS):
        raise ValueError("vocab_size must include all special tokens")
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainer=BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS, show_progress=True))
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    tok.save(save_path)
    return tok

def load_tokenizer(path):
    if not os.path.isfile(path):
        raise FileNotFoundError("tokenizer not found: {}".format(path))
    return Tokenizer.from_file(path)

def encode(tokenizer, text, add_bos=True, add_eos=True):
    ids = tokenizer.encode(text).ids
    if add_bos:
        bos = tokenizer.token_to_id("<bos>")
        if bos is None: raise ValueError("tokenizer is missing <bos>")
        ids.insert(0, bos)
    if add_eos:
        eos = tokenizer.token_to_id("<eos>")
        if eos is None: raise ValueError("tokenizer is missing <eos>")
        ids.append(eos)
    return ids

def decode(tokenizer, ids):
    return tokenizer.decode([int(i) for i in ids], skip_special_tokens=True)

def vocab_size_of(path):
    with open(path, encoding="utf-8") as f:
        return len(json.load(f)["model"]["vocab"])
