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


#: The padding token id. The uncached generator pads its batch with it, so a
#: faithful repetition penalty has to include it.
PAD_TOKEN_ID = 0


def _group_by_prompt_length(prompt_lengths: list[int]) -> list[list[int]]:
    """Group row indices by prompt length.

    Rows with the same prompt length can be generated together with no
    padding at all, which is what makes the key/value cache usable without
    an attention mask.
    """

    order = sorted(range(len(prompt_lengths)), key=lambda row: (prompt_lengths[row], row))
    groups: list[list[int]] = []
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and prompt_lengths[order[stop]] == prompt_lengths[order[start]]:
            stop += 1
        groups.append(order[start:stop])
        start = stop
    return groups


def _penalty_mask(
    sequences: list[list[int]],
    rows: list[int],
    global_max_prompt: int,
    finished: list[bool],
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Build the boolean mask of the tokens the repetition penalty applies to.

    The uncached generator pads its batch to the longest prompt, so the
    padding token is part of every shorter row's penalty set - and of a
    finished row's set too, because its window keeps growing after it
    stopped. A row that is not padded never sees the padding token.

    A mask over the vocabulary is used rather than a list of token ids,
    because rebuilding that list on every decode step meant copying a
    hundred-odd ids to the device per step.
    """

    mask = torch.zeros(len(rows), vocab_size, dtype=torch.bool, device=device)
    for index, row in enumerate(rows):
        tokens = sequences[row]
        if tokens:
            mask[index, torch.tensor(tokens, dtype=torch.long, device=device)] = True
        # A row shorter than the longest prompt is padded in the uncached
        # generator, so the padding token is in its penalty set. The rule is
        # per row: the rows of a group share a prompt length in production,
        # but the function has to be right for any set of rows it is handed.
        if global_max_prompt > len(tokens):
            mask[index, PAD_TOKEN_ID] = True
        # A finished row keeps growing its window in the uncached generator
        # without writing any more tokens, so the padding token enters its
        # penalty set as well.
        if finished[row]:
            mask[index, PAD_TOKEN_ID] = True
    return mask


def _generate_cached(
    model: ModernDecoderOnlyTransformer,
    sequences: list[list[int]],
    prompt_lengths: list[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    eos_token_id: int | None,
    device: torch.device,
) -> list[str]:
    """Generate with a key/value cache.

    The uncached generator re-runs the whole forward pass for every decoded
    token, so a 140-token completion costs the sum of every prefix length -
    roughly sixty times the work it needs to do. This path prefills the
    prompt once and then decodes one token at a time against the cached keys
    and values.

    Rows are grouped by prompt length so that no group needs padding: with
    equal lengths the cache holds exactly each row's own tokens, and the
    single-token query attends to all of them with no attention mask.
    """

    batch = len(sequences)
    global_max_prompt = max(prompt_lengths)
    num_layers = len(model.blocks)
    vocab_size = model.config.vocab_size
    finished = [False] * batch
    finish_reasons = ["length"] * batch

    for rows in _group_by_prompt_length(prompt_lengths):
        length = prompt_lengths[rows[0]]
        ids = torch.tensor(
            [sequences[row] for row in rows], dtype=torch.long, device=device
        )
        # The cache is allocated once, at its final size, and written in
        # place. Allocating it per step would mean a ``cudaFree`` per step,
        # and ``cudaFree`` synchronises the whole device.
        capacity = length + max_new_tokens
        past: list = [
            {"capacity": capacity, "filled": 0, "k": None, "v": None}
            for _ in range(num_layers)
        ]
        seen = _penalty_mask(
            sequences, rows, global_max_prompt, finished, vocab_size, device
        )
        row_index = torch.arange(len(rows), device=device)
        next_ids = ids
        for step in range(max_new_tokens):
            position = 0 if step == 0 else length + step - 1
            output = model(next_ids, position_offset=position, past_key_values=past)
            logits = output.logits[:, -1, :]
            if repetition_penalty != 1.0:
                penalised = torch.where(
                    logits < 0, logits * repetition_penalty, logits / repetition_penalty
                )
                logits = torch.where(seen, penalised, logits)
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

            seen[row_index, next_token] = True
            for index, row in enumerate(rows):
                if finished[row]:
                    continue
                sequences[row].append(int(next_token[index]))
                if eos_token_id is not None and int(next_token[index]) == eos_token_id:
                    finished[row] = True
                    finish_reasons[row] = "eos"
                    # A finished row's window keeps growing, so the padding
                    # token enters its penalty set.
                    seen[index, PAD_TOKEN_ID] = True
            if all(finished[row] for row in rows):
                break
            next_ids = next_token.unsqueeze(1)

    return finish_reasons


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
    use_cache: bool = True,
) -> GenerationOutput:
    """Generate continuations for a batch of tokenised prompts.

    ``use_cache`` selects the key/value-cached decoder. The two paths
    compute the same function - greedy decoding with a repetition penalty
    over the tokens produced so far - but the cached one prefills the
    prompt once instead of re-running the whole forward pass for every
    decoded token. The uncached path is kept so the two can be compared
    directly; ``scripts/compare_generation_paths.py`` does that on a real
    checkpoint.
    """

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

    if use_cache:
        finish_reasons = _generate_cached(
            model,
            sequences,
            prompt_lengths,
            max_new_tokens,
            temperature,
            top_p,
            repetition_penalty,
            eos_token_id,
            model_device,
        )
    else:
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
