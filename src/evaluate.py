"""Deterministic, token-weighted corpus perplexity evaluation."""
from __future__ import annotations
import argparse
import json
import math
import os
import torch
import yaml
from src.data import encode_texts_to_array, load_tinystories_texts
from src.model import TransformerConfig, TransformerLM
from src.tokenizer import encode, load_tokenizer

@torch.no_grad()
def corpus_nll(model, tokens, block_size, device, max_tokens=None):
    """Score every next-token target once; context is reset at chunk boundaries."""
    if len(tokens) < 2: raise ValueError("evaluation corpus needs at least two tokens")
    if max_tokens is not None and max_tokens < 1: raise ValueError("max_tokens must be positive")
    limit = min(len(tokens) - 1, max_tokens if max_tokens is not None else len(tokens) - 1)
    total_nll, count = 0.0, 0
    model.eval()
    # Each chunk has up to block_size inputs and same number of shifted targets.
    for start in range(0, limit, block_size):
        end = min(start + block_size, limit)
        x = torch.as_tensor(tokens[start:end], dtype=torch.long, device=device)[None, :]
        y = torch.as_tensor(tokens[start + 1:end + 1], dtype=torch.long, device=device)[None, :]
        logits, _, _ = model(x)
        nll = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        count += y.numel()
    mean_nll = total_nll / count
    return {"nll": mean_nll, "perplexity": math.exp(min(mean_nll, 80.0)),
            "tokens_scored": count}

def build_eval_texts(split, max_stories=2000, dedupe=False, train_hashes_path=None):
    """Create disjoint validation/test subsets from TinyStories validation.

    TinyStories has no official test split. Both subsets are deterministic
    slices of the same seed-42 shuffle of the official validation partition.
    """
    if max_stories < 1: raise ValueError("max_stories must be positive")
    pool = load_tinystories_texts("validation", max_stories * 2 + 2000, seed=42)
    if split == "validation":
        base = pool[:max_stories]
        candidates = pool[max_stories * 2:max_stories * 2 + 1000]
    elif split == "test":
        base = pool[max_stories:max_stories * 2]
        candidates = pool[max_stories * 2 + 1000:]
    else:
        raise ValueError("split must be validation or test")
    dropped = replaced = 0
    if dedupe:
        import hashlib, os
        path = train_hashes_path or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "data", "train_story_hashes.txt")
        if not os.path.isfile(path):
            raise FileNotFoundError("dedupe requires train story hashes; run build_train_hashes.py")
        with open(path, encoding="utf-8") as f:
            train_hashes = {line.strip() for line in f if line.strip()}
        is_clean = lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest() not in train_hashes
        kept = [story for story in base if is_clean(story)]
        dropped = len(base) - len(kept)
        replacements = [story for story in candidates if is_clean(story)][:dropped]
        if len(replacements) != dropped:
            raise RuntimeError("replacement pool exhausted during deduplication")
        base = kept + replacements
        replaced = len(replacements)
    return base, dropped, replaced

def build_model_config(cfg):
    return TransformerConfig(**cfg["model"])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--max_stories", type=int, default=2000)
    p.add_argument("--dedupe", action="store_true", help="remove train-overlap stories")
    p.add_argument("--train_hashes", default=None,
                   help="optional path to training-story SHA-256 hashes")
    p.add_argument("--max_tokens", type=int, default=None)
    p.add_argument("--output", default="logs/corpus_eval.json")
    a = p.parse_args()
    with open(a.config, encoding="utf-8") as f: cfg = yaml.safe_load(f)
    tok_path = a.tokenizer or cfg["paths"]["tokenizer"]
    tok = load_tokenizer(tok_path)
    if len(tok.get_vocab()) != cfg["model"]["vocab_size"]:
        raise ValueError("tokenizer vocabulary does not match model config")
    texts, dropped, replaced = build_eval_texts(
        a.split, a.max_stories, a.dedupe, train_hashes_path=a.train_hashes
    )
    ids = encode_texts_to_array(lambda s: encode(tok, s), texts)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TransformerLM(build_model_config(cfg)).to(device)
    ckpt = torch.load(a.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    result = corpus_nll(model, ids, cfg["model"]["block_size"], device, a.max_tokens)
    result.update({"split": a.split, "stories": len(texts), "checkpoint": a.checkpoint,
                   "device": device, "deduped": a.dedupe, "dropped_train_overlap": dropped,
                   "replacement_stories": replaced,
                   "method": "non-overlapping fixed context chunks; no context carry between chunks"})
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "w", encoding="utf-8") as f: json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

if __name__ == "__main__": main()
