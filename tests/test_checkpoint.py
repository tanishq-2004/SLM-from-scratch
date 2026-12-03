import random

import numpy as np
import torch
import pytest

from src.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_restores_model_optimizer_and_rng(tmp_path):
    torch.manual_seed(11)
    random.seed(11)
    np.random.seed(11)

    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model(torch.ones(2, 3)).square().mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(str(path), model, optimizer, 7, {"model": {"width": 3}})
    saved_parameters = [parameter.detach().clone() for parameter in model.parameters()]

    expected_python = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(3)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10)

    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    restored_model = torch.nn.Linear(3, 2)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
    checkpoint = load_checkpoint(
        str(path), restored_model, restored_optimizer, restore_rng=True
    )

    assert checkpoint["step"] == 7
    assert checkpoint["config"]["model"]["width"] == 3
    assert restored_optimizer.state
    for actual, expected in zip(restored_model.parameters(), saved_parameters):
        torch.testing.assert_close(actual, expected)

    assert random.random() == expected_python
    assert np.random.random() == expected_numpy
    torch.testing.assert_close(torch.rand(3), expected_torch)


def test_missing_checkpoint_fails_clearly(tmp_path):
    model = torch.nn.Linear(2, 2)
    with pytest.raises(FileNotFoundError):
        load_checkpoint(str(tmp_path / "missing.pt"), model)


def test_next_training_step_matches_after_resume(tmp_path):
    torch.manual_seed(123)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.Dropout(p=0.25),
        torch.nn.Linear(8, 2),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)

    def train_one_step(current_model, current_optimizer):
        current_model.train()
        inputs = torch.randn(6, 4)
        targets = torch.randn(6, 2)
        current_optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(current_model(inputs), targets)
        loss.backward()
        current_optimizer.step()

    train_one_step(model, optimizer)
    checkpoint_path = tmp_path / "resume.pt"
    save_checkpoint(str(checkpoint_path), model, optimizer, 1, {"test": True})

    # Continue uninterrupted and retain the exact state after the next step.
    train_one_step(model, optimizer)
    expected = [parameter.detach().clone() for parameter in model.parameters()]

    # Restore into newly initialized objects; checkpoint RNG must reproduce
    # both the random minibatch and Dropout mask used by the next step.
    resumed_model = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.Dropout(p=0.25),
        torch.nn.Linear(8, 2),
    )
    resumed_optimizer = torch.optim.AdamW(resumed_model.parameters(), lr=2e-3)
    load_checkpoint(
        str(checkpoint_path), resumed_model, resumed_optimizer, restore_rng=True
    )
    train_one_step(resumed_model, resumed_optimizer)

    for actual, wanted in zip(resumed_model.parameters(), expected):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


def test_resume_signature_detects_changed_data_and_tokenizer(tmp_path):
    from src.checkpoint import build_resume_signature

    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text('{"vocab": 1}', encoding="utf-8")
    config = {
        "seed": 42,
        "model": {"vocab_size": 16, "block_size": 8},
        "data": {"dataset": "toy", "max_train_stories": 10},
        "training": {"max_steps": 10, "learning_rate": 1e-3, "batch_size": 2},
    }
    train_tokens = np.arange(32, dtype=np.int64)
    val_tokens = np.arange(16, dtype=np.int64)

    initial = build_resume_signature(
        config, str(tokenizer_path), train_tokens, val_tokens
    )

    # Extending the planned run is supported; the data trajectory inputs
    # and all hyperparameters other than max_steps remain the same.
    extended_config = {
        **config,
        "training": {**config["training"], "max_steps": 20},
    }
    extended = build_resume_signature(
        extended_config, str(tokenizer_path), train_tokens, val_tokens
    )
    assert initial == extended

    changed_data = build_resume_signature(
        config, str(tokenizer_path), train_tokens + 1, val_tokens
    )
    assert changed_data != initial

    tokenizer_path.write_text('{"vocab": 2}', encoding="utf-8")
    changed_tokenizer = build_resume_signature(
        config, str(tokenizer_path), train_tokens, val_tokens
    )
    assert changed_tokenizer != initial
