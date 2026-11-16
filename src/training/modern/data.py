"""Token-budget batching for the modern trainer.

The Phase-7 pipeline padded every record in a batch to the longest member
and used a fixed batch size, so a batch of one 512-token record and seven
40-token records spent most of its compute on padding. That is wasteful at
29M parameters and unacceptable at 300M.

This module batches by a **token budget** instead: a batch holds as many
records as fit inside ``max_tokens`` (and never more than ``max_records``),
with the padding limited to the longest member of that batch. Records are
first grouped into length buckets so that records of similar length share a
batch, which keeps the padding fraction low without a custom kernel.

The batcher yields ``(input_ids, targets, attention_mask)`` triples with the
same conventions as the rest of the project: BOS at the start, EOS at the
end, and ``-100`` in the target positions that must not contribute to the
loss.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch

BOS = 2
EOS = 3
PAD = 0
IGNORE_INDEX = -100


@dataclass
class TrainingRecord:
    """A single tokenised training example."""

    sample_id: str
    ids: list[int]
    prompt_length: int
    loss_on_prompt: bool


class RecordStore:
    """Lazily loads JSONL records and caches their tokenised form."""

    def __init__(
        self,
        path: str | Path,
        tokenizer,
        max_length: int = 2048,
        cache: bool = True,
    ) -> None:
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.records: list[TrainingRecord] = []
        self._cache = cache
        self._load()

    def _load(self) -> None:
        with self.path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                record = self._build(raw, line_no)
                if record is not None:
                    self.records.append(record)

    def _build(self, raw: dict[str, Any], line_no: int) -> TrainingRecord | None:
        ids_field = raw.get("ids")
        if ids_field:
            ids = [int(i) for i in ids_field]
            prompt_length = int(raw.get("prompt_length", 0))
            loss_on_prompt = bool(raw.get("loss_on_prompt", True))
        else:
            prompt = raw.get("prompt")
            response = raw.get("response")
            if prompt is not None and response is not None:
                # Instruction records: the prompt is context only and must not
                # contribute to the loss, matching the Phase-7 masking rule.
                prompt_ids = list(self.tokenizer.encode(prompt))
                response_ids = list(self.tokenizer.encode(response))
                ids = [BOS] + prompt_ids + response_ids + [EOS]
                prompt_length = 1 + len(prompt_ids)
                loss_on_prompt = False
            else:
                text = raw.get("text")
                if text is None:
                    return None
                ids = list(self.tokenizer.encode(text))
                prompt_length = 0
                loss_on_prompt = True

        if len(ids) < 4:
            return None
        ids = ids[: self.max_length]
        if len(ids) < 4:
            return None
        if ids[0] != BOS:
            ids = [BOS] + ids[:-1]
        if ids[-1] != EOS:
            ids = ids[:-1] + [EOS]
        return TrainingRecord(
            sample_id=str(raw.get("sample_id", f"{self.path.name}:{line_no}")),
            ids=ids,
            prompt_length=min(prompt_length, len(ids)),
            loss_on_prompt=loss_on_prompt,
        )

    def __len__(self) -> int:
        return len(self.records)

    def token_count(self) -> int:
        return sum(len(r.ids) for r in self.records)


def _build_targets(record: TrainingRecord) -> list[int]:
    targets = list(record.ids)
    if not record.loss_on_prompt:
        for index in range(min(record.prompt_length, len(targets))):
            targets[index] = IGNORE_INDEX
    return targets


class TokenBudgetBatcher:
    """Groups records into batches under a token budget."""

    def __init__(
        self,
        records: Sequence[TrainingRecord],
        max_tokens: int = 8192,
        max_records: int = 64,
        bucket_tokens: int = 256,
        seed: int = 1337,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.records = list(records)
        self.max_tokens = max_tokens
        self.max_records = max_records
        self.bucket_tokens = bucket_tokens
        self.random = random.Random(seed)

    def _batches(self) -> list[list[TrainingRecord]]:
        buckets: dict[int, list[TrainingRecord]] = {}
        for record in self.records:
            key = len(record.ids) // self.bucket_tokens
            buckets.setdefault(key, []).append(record)

        batches: list[list[TrainingRecord]] = []
        for key in sorted(buckets):
            group = buckets[key]
            self.random.shuffle(group)
            current: list[TrainingRecord] = []
            current_max = 0
            for record in group:
                candidate_max = max(current_max, len(record.ids))
                projected = candidate_max * (len(current) + 1)
                if current and (projected > self.max_tokens or len(current) >= self.max_records):
                    batches.append(current)
                    current = [record]
                    current_max = len(record.ids)
                else:
                    current.append(record)
                    current_max = candidate_max
            if current:
                batches.append(current)
        self.random.shuffle(batches)
        return batches

    def epoch_batches(self) -> Iterator[list[TrainingRecord]]:
        yield from self._batches()

    def collate(
        self, batch: Sequence[TrainingRecord], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(len(r.ids) for r in batch)
        input_ids = torch.full((len(batch), max_len), PAD, dtype=torch.long, device=device)
        targets = torch.full((len(batch), max_len), IGNORE_INDEX, dtype=torch.long, device=device)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.bool, device=device)
        for row, record in enumerate(batch):
            length = len(record.ids)
            input_ids[row, :length] = torch.tensor(record.ids, dtype=torch.long, device=device)
            targets[row, :length] = torch.tensor(_build_targets(record), dtype=torch.long, device=device)
            attention_mask[row, :length] = True
        return input_ids, targets, attention_mask


def build_record_stores(
    dataset_dir: str | Path,
    tokenizer,
    max_length: int = 2048,
    splits: Sequence[str] = ("train", "validation"),
) -> dict[str, RecordStore]:
    stores: dict[str, RecordStore] = {}
    base = Path(dataset_dir)
    for split in splits:
        path = base / f"{split}.jsonl"
        if path.exists():
            stores[split] = RecordStore(path, tokenizer, max_length=max_length)
    if "train" not in stores:
        raise FileNotFoundError(f"no train split found in {base}")
    return stores
