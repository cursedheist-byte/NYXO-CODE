from __future__ import annotations

import pytest
import torch

from src.model import DecoderOnlyTransformer


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Build a safe API.",
        "मुझे एक API बनानी है।",
        "Is error ko fix karo.",
        "def add(a, b):\n\treturn a + b\n",
        "Unicode 🚀 café",
    ],
)
def test_tokenizer_ids_feed_model(tokenizer, model, text: str) -> None:
    ids = tokenizer.encode(text, add_special_tokens=True)
    input_ids = torch.tensor([ids], dtype=torch.long)
    output = model(input_ids)
    assert output.logits.shape[1] == len(ids)
    assert output.logits.shape[2] == tokenizer.vocab_size


def test_tokenizer_vocabulary_matches_model(model, tokenizer) -> None:
    assert model.vocab_size == tokenizer.vocab_size
