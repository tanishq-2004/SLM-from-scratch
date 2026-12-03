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
