from __future__ import annotations

import copy

import torch

from src.model import TrainingConfig, train_model


def test_training_updates_parameters(model, tokenizer) -> None:
    texts = ["def add(a, b):\n    return a + b\n", "def square(x):\n    return x * x\n"]
    sequences = [tokenizer.encode(text, add_special_tokens=True) for text in texts]
    before = copy.deepcopy(model.state_dict())
    result = train_model(
        model,
        sequences,
        sequences,
        tokenizer=tokenizer,
        config=TrainingConfig(epochs=1, batch_size=2, seed=5),
        device=torch.device("cpu"),
    )
    assert result["steps"] == 1
    changed = any(not torch.equal(before[name], value) for name, value in model.state_dict().items())
    assert changed
    assert result["train_loss_final"] >= 0
