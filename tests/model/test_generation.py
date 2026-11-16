from __future__ import annotations

import pytest
import torch
from torch import nn

from src.model import CausalLMOutput, DecoderOnlyTransformer, generate_ids, generate_text


def test_generation_protects_context_length(model, tokenizer) -> None:
    prompt_ids = torch.tensor([[tokenizer.token_id("<bos>")]], dtype=torch.long)
    with pytest.raises(ValueError, match="exceeds context"):
        generate_ids(model, prompt_ids, max_new_tokens=model.config.max_sequence_length)


def test_generation_returns_valid_ids(model, tokenizer) -> None:
    prompt = "def add(a, b):\n    "
    output = generate_text(model, tokenizer, prompt, max_new_tokens=4)
    assert isinstance(output, str)
    ids = tokenizer.encode(output)
    assert all(0 <= token_id < tokenizer.vocab_size for token_id in ids)


def test_generation_rejects_invalid_input_ids(model) -> None:
    with pytest.raises(ValueError, match="invalid vocabulary ID"):
        generate_ids(model, torch.tensor([[model.vocab_size]]), max_new_tokens=1)


class _EosModel(nn.Module):
    def __init__(self, vocab_size: int, context: int, eos_id: int) -> None:
        super().__init__()
        self.config = type("Config", (), {"max_sequence_length": context})()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.vocab_size = vocab_size
        self.eos_id = eos_id

    def forward(self, input_ids):
        logits = torch.full(
            (input_ids.shape[0], input_ids.shape[1], self.vocab_size),
            -100.0,
            device=input_ids.device,
        )
        logits[..., self.eos_id] = 100.0
        return CausalLMOutput(logits=logits)


def test_generation_stops_on_eos(tokenizer) -> None:
    eos_id = tokenizer.special_token_id("<eos>")
    dummy = _EosModel(tokenizer.vocab_size, 8, eos_id)
    ids = torch.tensor([[tokenizer.special_token_id("<bos>")]])
    generated = generate_ids(dummy, ids, max_new_tokens=5, eos_token_id=eos_id)
    assert generated.shape[1] == 2
    assert generated[0, -1].item() == eos_id
