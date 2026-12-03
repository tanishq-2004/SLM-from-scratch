"""Export a training checkpoint as a compact, weights-only inference artifact."""
from __future__ import annotations

import argparse
import os
import tempfile

import torch


def export_checkpoint(checkpoint_path, output_path):
    """Keep only model weights, config, and training step from a trusted checkpoint."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("training checkpoint must contain a model state dictionary")
    config = checkpoint.get("config")
    if not isinstance(config, dict) or "model" not in config:
        raise ValueError("training checkpoint must contain model configuration")

    payload = {
        "format_version": 1,
        "model": checkpoint["model"],
        "config": config,
        "step": int(checkpoint.get("step", 0)),
    }
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=".inference-", suffix=".tmp", dir=output_dir
    )
    os.close(descriptor)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, output_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

    print(
        "exported step {} to {} ({:.2f} MiB)".format(
            payload["step"], output_path,
            os.path.getsize(output_path) / (1024 ** 2),
        )
    )
    return payload


def main():
    parser = argparse.ArgumentParser(
        description="Export compact weights-only model artifact for inference."
    )
    parser.add_argument("--checkpoint", required=True,
                        help="trusted training checkpoint created by src.train")
    parser.add_argument("--output", default="checkpoints/model_inference.pt")
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
