"""Dataset acquisition and next-token batch sampling."""
from __future__ import annotations
import os
import urllib.request
import numpy as np
import torch

TINY_SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

def download_tiny_shakespeare(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not os.path.exists(path):
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, path)
    with open(path, encoding="utf-8") as f:
        return f.read()

def load_tinystories_texts(split="train", max_stories=None, seed=42):
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split=split)
    if max_stories is not None and len(ds) > max_stories:
        ds = ds.shuffle(seed=seed).select(range(max_stories))
    return ds["text"]

def encode_texts_to_array(encode_fn, texts):
    chunks = [np.asarray(encode_fn(t), dtype=np.int64) for t in texts]
    chunks = [x for x in chunks if x.size]
    if not chunks:
        raise ValueError("cannot encode an empty corpus")
    return np.concatenate(chunks)

def get_batch(data, batch_size, block_size, device, generator=None):
    if batch_size < 1 or block_size < 1:
        raise ValueError("batch_size and block_size must be positive")
    if len(data) <= block_size:
        raise ValueError("token stream must contain more tokens than block_size")
    starts = torch.randint(0, len(data) - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size)
    indices = starts[:, None] + offsets[None, :]
    arr = np.asarray(data)
    x = torch.from_numpy(arr[indices.numpy()].copy()).long()
    y = torch.from_numpy(arr[(indices + 1).numpy()].copy()).long()
    return x.to(device), y.to(device)
