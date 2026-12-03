import math

import numpy as np
import pytest
import torch

from src.evaluate import corpus_nll
from src.model import TransformerConfig, TransformerLM


def test_corpus_nll_scores_each_next_token_once_deterministically():
    torch.manual_seed(7)
    model = TransformerLM(
        TransformerConfig(
            vocab_size=20,
            block_size=4,
            n_layer=1,
            n_head=2,
            n_embd=8,
            dropout=0.0,
        )
    )
    model.eval()
    tokens = np.arange(1, 12, dtype=np.int64)

    first = corpus_nll(model, tokens, block_size=4, device="cpu")
    second = corpus_nll(model, tokens, block_size=4, device="cpu")

    assert first["tokens_scored"] == len(tokens) - 1
    assert first["nll"] > 0
    assert first["perplexity"] == pytest.approx(math.exp(first["nll"]))
    assert first == second


def test_corpus_nll_respects_token_limit_and_rejects_invalid_inputs():
    model = TransformerLM(
        TransformerConfig(
            vocab_size=20,
            block_size=4,
            n_layer=1,
            n_head=2,
            n_embd=8,
            dropout=0.0,
        )
    )
    tokens = np.arange(1, 12, dtype=np.int64)

    limited = corpus_nll(
        model, tokens, block_size=4, device="cpu", max_tokens=3
    )
    assert limited["tokens_scored"] == 3

    with pytest.raises(ValueError, match="at least two"):
        corpus_nll(model, np.array([1]), block_size=4, device="cpu")
    with pytest.raises(ValueError, match="max_tokens"):
        corpus_nll(model, tokens, block_size=4, device="cpu", max_tokens=0)
