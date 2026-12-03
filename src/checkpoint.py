"""Atomic, reproducible checkpoint save/load utilities."""
from __future__ import annotations
import hashlib
import json
import os
import random
import tempfile

import numpy as np
import torch

def _sha256_array(values):
    """Hash a contiguous NumPy array without making a second full-size copy."""
    array = np.asarray(values)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_resume_signature(config, tokenizer_path, train_tokens, val_tokens):
    """Fingerprint all inputs that must remain fixed when resuming training.

    max_steps is intentionally excluded so a run can be extended. All other
    training settings, dataset settings, model settings, tokenized corpora,
    seed, and tokenizer bytes must match.
    """
    training_config = {
        key: value for key, value in config["training"].items()
        if key != "max_steps"
    }
    stable_config = {
        "seed": config.get("seed", 42),
        "model": config["model"],
        "data": config["data"],
        "training": training_config,
    }
    config_bytes = json.dumps(
        stable_config, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return {
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "tokenizer_sha256": _sha256_file(tokenizer_path),
        "train_tokens_sha256": _sha256_array(train_tokens),
        "val_tokens_sha256": _sha256_array(val_tokens),
    }


def capture_rng_state():
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state

def restore_rng_state(state):
    if not state: return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])

def save_checkpoint(path, model, optimizer, step, config, extra=None, scaler=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "step": int(step), "config": config, "rng_state": capture_rng_state(),
               "extra": extra or {},
               "scaler": scaler.state_dict() if scaler is not None else None}
    fd, tmp = tempfile.mkstemp(prefix=".checkpoint-", suffix=".tmp",
                               dir=os.path.dirname(os.path.abspath(path)))
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.remove(tmp)

def load_checkpoint(path, model, optimizer=None, map_location="cpu", restore_rng=True, scaler=None):
    if not os.path.isfile(path): raise FileNotFoundError(path)
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if "model" not in ckpt or "step" not in ckpt:
        raise ValueError("invalid checkpoint: expected model and step")
    model.load_state_dict(ckpt["model"], strict=True)
    if optimizer is not None:
        if "optimizer" not in ckpt: raise ValueError("checkpoint has no optimizer state")
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if restore_rng: restore_rng_state(ckpt.get("rng_state"))
    return ckpt
