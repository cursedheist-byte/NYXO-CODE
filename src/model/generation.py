"""Autoregressive text generation for the reference model."""

from __future__ import annotations

import torch

from src.tokenizer import NyxoTokenizer

from .transformer import DecoderOnlyTransformer


@torch.no_grad()
def generate_ids(
    model: DecoderOnlyTransformer,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    temperature: float = 0.0,
    top_k: int | None = None,
    repetition_penalty: float = 1.0,
    repetition_window: int = 64,
) -> torch.Tensor:
    """Generate IDs without silently truncating the prompt or context."""

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("generation currently requires input_ids with shape [1, sequence_length]")
    if input_ids.dtype != torch.long:
        raise ValueError("generation input_ids must use torch.long")
    if input_ids.shape[1] == 0:
        raise ValueError("generation requires a non-empty prompt token sequence")
    if input_ids.numel() and (
        input_ids.min().item() < 0 or input_ids.max().item() >= model.vocab_size
    ):
        raise ValueError("generation input_ids contains an invalid vocabulary ID")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if temperature < 0.0:
        raise ValueError("temperature must be non-negative")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive when provided")
    if repetition_penalty < 1.0:
        raise ValueError("repetition_penalty must be at least 1.0")
    if repetition_window < 1:
        raise ValueError("repetition_window must be positive")
    if input_ids.shape[1] + max_new_tokens > model.config.max_sequence_length:
        raise ValueError(
            "prompt plus max_new_tokens exceeds context; shorten the prompt or lower max_new_tokens"
        )

    generated = input_ids
    generated_tokens: list[int] = []
    model.eval()
    for _ in range(max_new_tokens):
        output = model(generated)
        next_logits = output.logits[:, -1, :]
        if repetition_penalty > 1.0 and generated_tokens:
            recent = set(generated_tokens[-repetition_window:])
            for token_id in recent:
                if next_logits[0, token_id] > 0:
                    next_logits[0, token_id] /= repetition_penalty
                else:
                    next_logits[0, token_id] *= repetition_penalty
        if temperature == 0.0:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            if top_k is not None:
                values, _ = torch.topk(next_logits, min(top_k, next_logits.shape[-1]), dim=-1)
                cutoff = values[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))
            probabilities = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
        generated_tokens.append(int(next_token.item()))
        generated = torch.cat([generated, next_token], dim=1)
        if eos_token_id is not None and int(next_token.item()) == eos_token_id:
            break
    return generated


@torch.no_grad()
def generate_text(
    model: DecoderOnlyTransformer,
    tokenizer: NyxoTokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    repetition_penalty: float = 1.0,
    add_bos_token: bool = False,
) -> str:
    """Encode, generate, and decode through the approved tokenizer interface."""

    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if add_bos_token:
        prompt_ids = [tokenizer.special_token_id("<bos>"), *prompt_ids]
    if not prompt_ids:
        raise ValueError("generation requires a non-empty prompt")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = generate_ids(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.special_token_id("<eos>"),
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
    )
    return tokenizer.decode(generated[0].tolist(), skip_special_tokens=True)
