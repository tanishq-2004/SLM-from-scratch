from types import SimpleNamespace

import pytest
import torch
from fastapi import HTTPException
from pydantic import ValidationError

import app.main as api


class StubTokenizer:
    def token_to_id(self, token):
        assert token == "<bos>"
        return 1

    def encode(self, text):
        return SimpleNamespace(ids=[2, 3, 4, 5])

    def decode(self, ids, skip_special_tokens=True):
        return "decoded:" + ",".join(str(token) for token in ids)


class StubModel:
    def generate(self, idx, max_new_tokens, temperature, top_k, top_p, use_cache):
        suffix = torch.full(
            (idx.size(0), max_new_tokens), 9, dtype=torch.long, device=idx.device
        )
        return torch.cat((idx, suffix), dim=1)


def test_generate_endpoint_logic_crops_prompt_and_returns_token_counts(monkeypatch):
    monkeypatch.setattr(api, "_model", StubModel())
    monkeypatch.setattr(api, "_tokenizer", StubTokenizer())
    monkeypatch.setattr(api, "_block_size", 3)

    response = api.generate(
        api.GenerateRequest(prompt="hello", max_new_tokens=2, temperature=0)
    )

    assert response["prompt"] == "hello"
    assert response["prompt_tokens"] == 3
    assert response["total_tokens"] == 5
    assert response["generated"] == "decoded:3,4,5,9,9"


def test_generate_request_rejects_invalid_ranges():
    with pytest.raises(ValidationError):
        api.GenerateRequest(prompt="", max_new_tokens=0)
    with pytest.raises(ValidationError):
        api.GenerateRequest(prompt="valid", temperature=3.0)
    with pytest.raises(ValidationError):
        api.GenerateRequest(prompt="valid", top_p=0.0)


def test_generate_without_checkpoint_returns_service_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_model", None)
    monkeypatch.setattr(api, "_tokenizer", None)
    monkeypatch.setattr(api, "MODEL_PATH", str(tmp_path / "missing.pt"))
    monkeypatch.setattr(api, "TOKENIZER_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setattr(api, "CONFIG_PATH", str(tmp_path / "missing.yaml"))

    with pytest.raises(HTTPException) as exc_info:
        api.generate(api.GenerateRequest())

    assert exc_info.value.status_code == 503
