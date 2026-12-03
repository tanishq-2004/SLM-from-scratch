import torch

from src.export import export_checkpoint
from src.model import TransformerConfig, TransformerLM


def test_export_keeps_only_safe_inference_artifacts(tmp_path):
    config = {
        "model": {
            "vocab_size": 32,
            "block_size": 8,
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 8,
            "dropout": 0.0,
            "pos_type": "learned",
            "bias": False,
        },
        "training": {"max_steps": 12},
    }
    model = TransformerLM(TransformerConfig(**config["model"]))
    source = tmp_path / "training.pt"
    target = tmp_path / "inference.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": {"large_unused_state": torch.ones(100)},
            "rng_state": {"ignored": "training-only"},
            "config": config,
            "step": 12,
        },
        source,
    )

    exported = export_checkpoint(str(source), str(target))
    loaded = torch.load(target, map_location="cpu", weights_only=True)

    assert exported["format_version"] == 1
    assert loaded["format_version"] == 1
    assert loaded["step"] == 12
    assert set(loaded) == {"format_version", "model", "config", "step"}
    assert "optimizer" not in loaded
    assert "rng_state" not in loaded

    restored = TransformerLM(TransformerConfig(**config["model"]))
    restored.load_state_dict(loaded["model"], strict=True)
    for actual, expected in zip(restored.parameters(), model.parameters()):
        torch.testing.assert_close(actual, expected)
