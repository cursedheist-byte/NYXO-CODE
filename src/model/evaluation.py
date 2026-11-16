"""Reference-model measurements without benchmark claims."""

from __future__ import annotations

import time
from typing import Any

import torch

from src.tokenizer import NyxoTokenizer

from .generation import generate_text
from .training import evaluate_loss
from .transformer import DecoderOnlyTransformer


def evaluate_model(
    model: DecoderOnlyTransformer,
    tokenizer: NyxoTokenizer,
    validation_sequences: list[list[int]],
    *,
    device: torch.device,
    prompt: str,
    max_new_tokens: int = 16,
    model_initialization_seconds: float | None = None,
    checkpoint_size_bytes: int | None = None,
) -> dict[str, Any]:
    model.to(device)
    pad_token_id = tokenizer.special_token_id("<pad>")
    start = time.perf_counter()
    validation_loss = evaluate_loss(
        model,
        validation_sequences,
        pad_token_id=pad_token_id,
        batch_size=4,
        device=device,
    )
    loss_seconds = time.perf_counter() - start
    prompt_ids = tokenizer.encode(prompt)
    forward_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    forward_start = time.perf_counter()
    model(forward_ids)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - forward_start
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    generation_start = time.perf_counter()
    generated = generate_text(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    generation_seconds = time.perf_counter() - generation_start
    result: dict[str, Any] = {
        "parameter_count": model.parameter_count(),
        "trainable_parameter_count": model.parameter_count(trainable_only=True),
        "validation_loss": validation_loss,
        "validation_seconds": loss_seconds,
        "forward_seconds": forward_seconds,
        "generation_seconds": generation_seconds,
        "prompt": prompt,
        "generated_text": generated,
        "device": str(device),
        "tokenizer_model_compatible": model.vocab_size == tokenizer.vocab_size,
    }
    if model_initialization_seconds is not None:
        result["model_initialization_seconds"] = model_initialization_seconds
    if checkpoint_size_bytes is not None:
        result["checkpoint_size_bytes"] = checkpoint_size_bytes
    if device.type == "cuda":
        result["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    return result
