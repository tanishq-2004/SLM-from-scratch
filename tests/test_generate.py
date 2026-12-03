import copy

import pytest
import torch
import yaml

import src.generate as generate
from src.model import TransformerConfig, TransformerLM


def tiny_config():
    return {
        "vocab_size": 32,
        "block_size": 8,
        "n_layer": 1,
        "n_head": 2,
        "n_embd": 8,
        "dropout": 0.0,
        "pos_type": "learned",
        "bias": False,
    }


class StubTokenizer:
    def __init__(self, vocab_size):
        self._vocab = {"token_{}".format(i): i for i in range(vocab_size)}

    def get_vocab(self):
        return self._vocab


def write_config(path, model_config, tokenizer_path):
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"model": model_config, "paths": {"tokenizer": str(tokenizer_path)}},
            handle,
        )


def test_load_model_and_tokenizer_checks_artifact_compatibility(tmp_path, monkeypatch):
    model_config = tiny_config()
    tokenizer = StubTokenizer(model_config["vocab_size"])
    monkeypatch.setattr(generate, "load_tokenizer", lambda _path: tokenizer)

    model = TransformerLM(TransformerConfig(**model_config))
    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {"config": {"model": model_config}, "model": model.state_dict()},
        checkpoint_path,
    )
    config_path = tmp_path / "config.yaml"
    write_config(config_path, model_config, tmp_path / "tokenizer.json")

    loaded_model, loaded_tokenizer = generate.load_model_and_tokenizer(
        str(config_path), str(checkpoint_path), None, torch.device("cpu")
    )
    assert loaded_model.training is False
    assert loaded_model.num_parameters() == model.num_parameters()
    assert loaded_tokenizer is tokenizer


def test_load_model_rejects_tokenizer_vocab_mismatch(tmp_path, monkeypatch):
    model_config = tiny_config()
    monkeypatch.setattr(
        generate, "load_tokenizer",
        lambda _path: StubTokenizer(model_config["vocab_size"] - 1),
    )
    config_path = tmp_path / "config.yaml"
    write_config(config_path, model_config, tmp_path / "tokenizer.json")

    with pytest.raises(ValueError, match="tokenizer vocab"):
        generate.load_model_and_tokenizer(
            str(config_path), str(tmp_path / "unused.pt"), None, torch.device("cpu")
        )


def test_load_model_rejects_checkpoint_config_mismatch(tmp_path, monkeypatch):
    model_config = tiny_config()
    monkeypatch.setattr(
        generate, "load_tokenizer",
        lambda _path: StubTokenizer(model_config["vocab_size"]),
    )
    incompatible = copy.deepcopy(model_config)
    incompatible["block_size"] = model_config["block_size"] + 1
    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {"config": {"model": incompatible}, "model": {}},
        checkpoint_path,
    )
    config_path = tmp_path / "config.yaml"
    write_config(config_path, model_config, tmp_path / "tokenizer.json")

    with pytest.raises(ValueError, match="checkpoint architecture"):
        generate.load_model_and_tokenizer(
            str(config_path), str(checkpoint_path), None, torch.device("cpu")
        )
