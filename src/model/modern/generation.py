"""Batched sampling for the modern decoder-only model.

Generation is batched over prompts because the evaluation suite runs
hundreds of tasks per checkpoint and the per-task overhead dominates at this
model size. Each sequence in a batch is advanced independently and finished
sequences simply stop contributing tokens, which keeps the returned tensors
rectangular without masking work out of the forward pass.

The decoder is intentionally simple: greedy decoding, or nucleus sampling with
an explicit temperature. The Phase-7 evaluation protocol fixed the decoder to
greedy with a repetition penalty, so greedy remains the default and the
sampling path exists for data generation (rejection sampling) rather than
for scoring.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .transformer import ModernDecoderOnlyTransformer


@dataclass
class GenerationOutput:
    token_ids: list[list[int]]
    texts: list[str]
    finish_reasons: list[str]


def _repetition_penalty(
    logits: torch.Tensor, sequences: torch.Tensor, penalty: float
) -> torch.Tensor:
    """Apply a repetition penalty to tokens that already appear in ``sequences``."""

    if penalty == 1.0:
        return logits
    gathered = torch.gather(logits, 1, sequences.clamp(min=0))
    adjusted = torch.where(gathered < 0, gathered * penalty, gathered / penalty)
    return logits.scatter(1, sequences.clamp(min=0), adjusted)


def generate_batch(
    model: ModernDecoderOnlyTransformer,
    prompt_ids: list[list[int]],
    tokenizer,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    bos_token_id: int | None = None,
    eos_token_id: int | None = None,
    device: torch.device | None = None,
) -> GenerationOutput:
    """Generate continuations for a batch of tokenised prompts."""

    if not prompt_ids:
        return GenerationOutput(token_ids=[], texts=[], finish_reasons=[])

    model_device = device or next(model.parameters()).device
    model.eval()

    sequences: list[list[int]] = []
    for prompt in prompt_ids:
        tokens = list(prompt)
        if bos_token_id is not None and (not tokens or tokens[0] != bos_token_id):
            tokens = [bos_token_id] + tokens
        sequences.append(tokens)

    max_len = max(len(s) for s in sequences)
    input_ids = torch.full((len(sequences), max_len), 0, dtype=torch.long, device=model_device)
    for row, tokens in enumerate(sequences):
        input_ids[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.long, device=model_device)
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long, device=model_device)

    finished = torch.zeros(len(sequences), dtype=torch.bool, device=model_device)
    finish_reasons = ["length"] * len(sequences)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(input_ids).logits[:, -1, :]
            logits = _repetition_penalty(logits, input_ids, repetition_penalty)
            if temperature > 0:
                probs = F.softmax(logits / temperature, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative - sorted_probs > top_p
                sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                choice = torch.multinomial(sorted_probs, 1)
                next_token = sorted_idx.gather(1, choice).squeeze(1)
            else:
                next_token = logits.argmax(dim=-1)

            next_token = torch.where(
                finished, torch.full_like(next_token, 0), next_token
            )
            for row in range(len(sequences)):
                if not finished[row]:
                    sequences[row].append(int(next_token[row]))
                    if eos_token_id is not None and int(next_token[row]) == eos_token_id:
                        finished[row] = True
                        finish_reasons[row] = "eos"
            if bool(finished.all()):
                break
            input_ids = torch.cat([input_ids, next_token.unsqueeze(1)], dim=1)
            lengths = lengths + 1

    token_ids: list[list[int]] = []
    texts: list[str] = []
    for row, tokens in enumerate(sequences):
        if eos_token_id is not None and eos_token_id in tokens:
            tokens = tokens[: tokens.index(eos_token_id)]
        token_ids.append(tokens)
        texts.append(tokenizer.decode(tokens))

    return GenerationOutput(token_ids=token_ids, texts=texts, finish_reasons=finish_reasons)
