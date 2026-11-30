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
    """The result of a batched generation.

    ``token_ids`` and ``texts`` are the **generated continuation only** - the
    prompt is not included. ``full_token_ids`` and ``full_texts`` carry the
    whole sequence (prompt + continuation) for callers that need it.

    The distinction is not cosmetic. The Phase-7 evaluation protocol scores
    the continuation, because the solution of an instruction-mode task is
    the code the model wrote, not the instruction it was given. Returning
    the prompt as part of the completion silently turns every instruction
    task into a syntax error and makes a modern checkpoint's score
    incomparable with the Phase-7 baseline it has to beat.
    """

    token_ids: list[list[int]]
    texts: list[str]
    full_token_ids: list[list[int]]
    full_texts: list[str]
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
        return GenerationOutput(
            token_ids=[],
            texts=[],
            full_token_ids=[],
            full_texts=[],
            finish_reasons=[],
        )

    model_device = device or next(model.parameters()).device
    model.eval()

    sequences: list[list[int]] = []
    #: How many tokens of each sequence are the prompt (BOS included). The
    #: continuation starts after this, and it is what the Phase-7 protocol
    #: scores.
    prompt_lengths: list[int] = []
    for prompt in prompt_ids:
        tokens = list(prompt)
        if bos_token_id is not None and (not tokens or tokens[0] != bos_token_id):
            tokens = [bos_token_id] + tokens
        sequences.append(tokens)
        prompt_lengths.append(len(tokens))

    batch = len(sequences)
    max_prompt = max(prompt_lengths)
    # The batch is **right padded**: every row's real tokens start at
    # position 0, so the rotary positions are the ones the model was trained
    # with. The padding sits after a row's real tokens, and causal attention
    # means nothing before it can see it.
    total = max_prompt + max_new_tokens
    input_ids = torch.full((batch, total), 0, dtype=torch.long, device=model_device)
    for row, tokens in enumerate(sequences):
        input_ids[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.long, device=model_device)

    finished = torch.zeros(batch, dtype=torch.bool, device=model_device)
    finish_reasons = ["length"] * batch
    rows = torch.arange(batch, device=model_device)

    with torch.no_grad():
        for step in range(max_new_tokens):
            window = max_prompt + step
            logits = model(input_ids[:, :window]).logits
            # The last **real** token of a row is at its own position, not at
            # the end of the padded tensor. Reading ``logits[:, -1, :]`` here
            # would feed every short row a context that ends in padding, and
            # the model - which has never seen a padding token in training -
            # answers with padding, which decodes to an empty string.
            index = torch.tensor(
                [len(sequences[row]) - 1 for row in range(batch)], device=model_device
            )
            next_logits = logits[rows, index]
            next_logits = _repetition_penalty(
                next_logits, input_ids[:, :window], repetition_penalty
            )
            if temperature > 0:
                probs = F.softmax(next_logits / temperature, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative - sorted_probs > top_p
                sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                choice = torch.multinomial(sorted_probs, 1)
                next_token = sorted_idx.gather(1, choice).squeeze(1)
            else:
                next_token = next_logits.argmax(dim=-1)

            next_token = torch.where(
                finished, torch.full_like(next_token, 0), next_token
            )
            for row in range(batch):
                if not finished[row]:
                    sequences[row].append(int(next_token[row]))
                    # The new token goes into the row's own next position,
                    # over the padding that was there.
                    input_ids[row, len(sequences[row]) - 1] = int(next_token[row])
                    if eos_token_id is not None and int(next_token[row]) == eos_token_id:
                        finished[row] = True
                        finish_reasons[row] = "eos"
            if bool(finished.all()):
                break

    token_ids: list[list[int]] = []
    texts: list[str] = []
    full_token_ids: list[list[int]] = []
    full_texts: list[str] = []
    for row, tokens in enumerate(sequences):
        prompt_length = prompt_lengths[row]
        continuation = tokens[prompt_length:]
        if eos_token_id is not None and eos_token_id in continuation:
            continuation = continuation[: continuation.index(eos_token_id)]
        full = list(tokens)
        if eos_token_id is not None and eos_token_id in full:
            full = full[: full.index(eos_token_id)]
        full_token_ids.append(full)
        full_texts.append(tokenizer.decode(full))
        token_ids.append(continuation)
        texts.append(tokenizer.decode(continuation))

    return GenerationOutput(
        token_ids=token_ids,
        texts=texts,
        full_token_ids=full_token_ids,
        full_texts=full_texts,
        finish_reasons=finish_reasons,
    )
