"""Tiny reproducible next-token training loop."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from src.tokenizer import NyxoTokenizer

from .transformer import DecoderOnlyTransformer


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 3e-3
    weight_decay: float = 0.01
    gradient_clip_norm: float = 1.0
    epochs: int = 10
    batch_size: int = 4
    seed: int = 1337

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_batch(
    sequences: list[list[int]],
    *,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad sequences and construct teacher-forcing inputs/targets."""

    if not sequences:
        raise ValueError("Cannot build a batch from no sequences")
    max_length = max(len(sequence) for sequence in sequences)
    if max_length < 2:
        raise ValueError("Each sequence must contain at least two tokens")
    padded = torch.full(
        (len(sequences), max_length), pad_token_id, dtype=torch.long, device=device
    )
    for row, sequence in enumerate(sequences):
        padded[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=device)
    input_ids = padded[:, :-1]
    targets = padded[:, 1:]
    attention_mask = input_ids.ne(pad_token_id)
    return input_ids, targets, attention_mask


def _batch_indices(length: int, batch_size: int, rng: random.Random):
    indices = list(range(length))
    rng.shuffle(indices)
    for start in range(0, length, batch_size):
        yield indices[start : start + batch_size]


@torch.no_grad()
def evaluate_loss(
    model: DecoderOnlyTransformer,
    sequences: list[list[int]],
    *,
    pad_token_id: int,
    batch_size: int,
    device: torch.device,
) -> float:
    if not sequences:
        return float("nan")
    was_training = model.training
    model.eval()
    losses: list[float] = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        input_ids, targets, attention_mask = build_batch(
            batch, pad_token_id=pad_token_id, device=device
        )
        output = model(input_ids, targets=targets, attention_mask=attention_mask)
        assert output.loss is not None
        losses.append(float(output.loss.item()))
    if was_training:
        model.train()
    return sum(losses) / len(losses)


def train_model(
    model: DecoderOnlyTransformer,
    train_sequences: list[list[int]],
    validation_sequences: list[list[int]],
    *,
    tokenizer: NyxoTokenizer,
    config: TrainingConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Train with teacher forcing and return serializable metrics."""

    if not train_sequences:
        raise ValueError("Training requires at least one sequence")
    set_seed(config.seed)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    pad_token_id = tokenizer.special_token_id("<pad>")
    rng = random.Random(config.seed)
    history: list[dict[str, float | int]] = []
    global_step = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        for indices in _batch_indices(len(train_sequences), config.batch_size, rng):
            batch = [train_sequences[index] for index in indices]
            input_ids, targets, attention_mask = build_batch(
                batch, pad_token_id=pad_token_id, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(input_ids, targets=targets, attention_mask=attention_mask)
            assert output.loss is not None
            output.loss.backward()
            clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            epoch_losses.append(float(output.loss.item()))
            global_step += 1

        train_loss = sum(epoch_losses) / len(epoch_losses)
        validation_loss = evaluate_loss(
            model,
            validation_sequences,
            pad_token_id=pad_token_id,
            batch_size=config.batch_size,
            device=device,
        )
        history.append(
            {
                "epoch": epoch,
                "step": global_step,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )

    return {
        "epochs": config.epochs,
        "steps": global_step,
        "seed": config.seed,
        "train_loss_initial": history[0]["train_loss"],
        "train_loss_final": history[-1]["train_loss"],
        "validation_loss_final": history[-1]["validation_loss"],
        "history": history,
        "perplexity_final": math.exp(history[-1]["validation_loss"]),
    }
