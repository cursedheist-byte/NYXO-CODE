"""Incremental processed-sample and token-batch readers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch

from src.tokenizer import NyxoTokenizer

from .preprocessing import PreparedSample, PreprocessingError
from .splitting import SplitAssignment


@dataclass(frozen=True)
class TokenBatch:
    sequences: tuple[tuple[int, ...], ...]
    sample_ids: tuple[str, ...]

    @property
    def token_count(self) -> int:
        return sum(len(sequence) for sequence in self.sequences)


def iter_prepared_samples(path: str | Path) -> Iterator[PreparedSample]:
    """Read processed JSONL one record at a time and validate its content hash."""

    with Path(path).open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                line = raw_line.decode("utf-8", errors="strict")
                values = json.loads(line)
                if not isinstance(values, dict):
                    raise PreprocessingError("processed JSONL record is not an object")
                yield PreparedSample.from_dict(values)
            except (UnicodeDecodeError, json.JSONDecodeError, PreprocessingError) as exc:
                raise PreprocessingError(f"Invalid processed record at line {line_number}: {exc}") from exc


def iter_split_samples(
    path: str | Path,
    assignment: SplitAssignment,
    split: str,
) -> Iterator[PreparedSample]:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown split: {split}")
    assignment.validate()
    for sample in iter_prepared_samples(path):
        if assignment.sample_to_split.get(sample.sample_id) == split:
            yield sample


def iter_token_batches(
    path: str | Path,
    assignment: SplitAssignment,
    split: str,
    tokenizer: NyxoTokenizer,
    *,
    batch_size: int,
    max_sequence_length: int,
    add_special_tokens: bool = True,
    device: torch.device | None = None,
) -> Iterator[TokenBatch]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    sequences: list[tuple[int, ...]] = []
    sample_ids: list[str] = []
    for sample in iter_split_samples(path, assignment, split):
        token_ids = tokenizer.encode(sample.text, add_special_tokens=add_special_tokens)
        if len(token_ids) > max_sequence_length:
            raise ValueError(
                f"Sample {sample.sample_id!r} has {len(token_ids)} tokens, exceeding context {max_sequence_length}"
            )
        sequences.append(tuple(token_ids))
        sample_ids.append(sample.sample_id)
        if len(sequences) == batch_size:
            yield TokenBatch(tuple(sequences), tuple(sample_ids))
            sequences, sample_ids = [], []
    if sequences:
        yield TokenBatch(tuple(sequences), tuple(sample_ids))
