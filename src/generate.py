"""Command-line text generation from a trained SLM checkpoint.

Example:
    python -m src.generate --config configs/small.yaml \
        --checkpoint checkpoints/ckpt_step_8000.pt \
        --prompt "Once upon a time" --max_new_tokens 80
"""
from __future__ import annotations

import argparse
import math
import random

import numpy as np
import torch
import yaml

from src.model import TransformerConfig, TransformerLM
from src.tokenizer import decode, load_tokenizer


def load_model_and_tokenizer(config_path, checkpoint_path, tokenizer_path, device):
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or "model" not in config or "paths" not in config:
        raise ValueError("configuration must contain model and paths sections")

    model_config = TransformerConfig(**config["model"])
    tokenizer_file = tokenizer_path or config["paths"]["tokenizer"]
    tokenizer = load_tokenizer(tokenizer_file)
    actual_vocab = len(tokenizer.get_vocab())
    if actual_vocab != model_config.vocab_size:
        raise ValueError(
            "tokenizer vocab {} does not match model vocab {}".format(
                actual_vocab, model_config.vocab_size
            )
        )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    saved_model_config = checkpoint.get("config", {}).get("model")
    if saved_model_config is not None and saved_model_config != config["model"]:
        raise ValueError("checkpoint architecture does not match the supplied config")

    model = TransformerLM(model_config).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate text with the trained SLM.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50,
                        help="0 disables top-k filtering")
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.max_new_tokens < 0:
        parser.error("--max_new_tokens must be non-negative")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and non-negative")
    if args.top_k < 0:
        parser.error("--top_k must be non-negative")
    if args.top_p is not None and not 0.0 < args.top_p <= 1.0:
        parser.error("--top_p must be in (0, 1]")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model, tokenizer = load_model_and_tokenizer(
        args.config, args.checkpoint, args.tokenizer, device
    )
    bos_id = tokenizer.token_to_id("<bos>")
    if bos_id is None:
        parser.error("tokenizer does not contain the required <bos> token")
    prompt_ids = [bos_id] + tokenizer.encode(args.prompt).ids
    prompt_ids = prompt_ids[-model.config.block_size:]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.inference_mode():
        output = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k or None,
            top_p=args.top_p,
            use_cache=True,
        )
    print(decode(tokenizer, output[0].tolist()))


if __name__ == "__main__":
    main()
