"""Create hashes for the exact TinyStories subset used by a training config."""
from __future__ import annotations

import argparse
import hashlib
import os

import yaml

from src.data import load_tinystories_texts


def main():
    parser = argparse.ArgumentParser(
        description="Build exact-story hashes for deduplicated held-out evaluation."
    )
    parser.add_argument("--config", default="configs/small.yaml")
    parser.add_argument("--output", default="data/train_story_hashes.txt")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config.get("data", {}).get("dataset") != "tinystories":
        parser.error("training-story hashes require a TinyStories config")

    seed = config.get("seed", 42)
    max_stories = config["data"].get("max_train_stories")
    texts = load_tinystories_texts("train", max_stories, seed=seed)

    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        for story in texts:
            digest = hashlib.sha256(story.encode("utf-8")).hexdigest()
            handle.write(digest + "\n")
    print("wrote {} training-story hashes to {}".format(len(texts), args.output))


if __name__ == "__main__":
    main()
