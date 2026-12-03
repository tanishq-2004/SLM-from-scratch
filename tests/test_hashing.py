import hashlib
import sys

import yaml

import build_train_hashes


def test_build_train_hashes_uses_configured_training_subset(tmp_path, monkeypatch):
    config_path = tmp_path / "tiny.yaml"
    output_path = tmp_path / "hashes.txt"
    config_path.write_text(
        yaml.safe_dump(
            {
                "seed": 7,
                "data": {
                    "dataset": "tinystories",
                    "max_train_stories": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    observed = {}

    def fake_load(split, max_stories, seed):
        observed.update(split=split, max_stories=max_stories, seed=seed)
        return ["first story", "second story"]

    monkeypatch.setattr(build_train_hashes, "load_tinystories_texts", fake_load)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_train_hashes.py",
            "--config",
            str(config_path),
            "--output",
            str(output_path),
        ],
    )

    build_train_hashes.main()

    assert observed == {
        "split": "train",
        "max_stories": 2,
        "seed": 7,
    }
    expected = [
        hashlib.sha256(text.encode("utf-8")).hexdigest()
        for text in ("first story", "second story")
    ]
    assert output_path.read_text(encoding="utf-8").splitlines() == expected
