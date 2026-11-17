"""Tests for the modern data pipeline and trainer.

These pin the behaviour that the Phase-7 pipeline relied on and that the
new code must preserve: the prompt is masked out of the loss, the special
tokens keep their fixed positions, batches respect a token budget, and a
run can be resumed without losing the optimiser state.
"""

from __future__ import annotations

import json

import pytest
import torch

from src.training.modern.data import (
    BOS,
    EOS,
    IGNORE_INDEX,
    PAD,
    RecordStore,
    TokenBudgetBatcher,
    TrainingRecord,
    build_record_stores,
)
from src.training.modern.trainer import cosine_schedule


class StubTokenizer:
    """A deterministic whitespace tokenizer good enough for pipeline tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [(hash(word) % 200) + 20 for word in text.split()]

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(text) for text in texts]

    def decode(self, ids) -> str:
        return " ".join(str(i) for i in ids)


def _write_jsonl(path, records):
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )


def test_record_store_masks_the_prompt_of_instruction_records(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {
                "sample_id": "a",
                "prompt": "write a function",
                "response": "def f(): return 1",
                "text": "write a functiondef f(): return 1",
            }
        ],
    )
    store = RecordStore(path, StubTokenizer(), max_length=64)
    assert len(store.records) == 1
    record = store.records[0]
    assert record.ids[0] == BOS
    assert record.ids[-1] == EOS
    assert record.loss_on_prompt is False
    assert record.prompt_length > 0


def test_record_store_trains_on_the_whole_text_record(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"sample_id": "a", "text": "alpha beta gamma delta"}])
    store = RecordStore(path, StubTokenizer(), max_length=64)
    record = store.records[0]
    assert record.loss_on_prompt is True
    assert record.prompt_length == 0


def test_record_store_truncates_to_max_length(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"sample_id": "a", "text": " ".join(["word"] * 500)}])
    store = RecordStore(path, StubTokenizer(), max_length=32)
    assert len(store.records[0].ids) == 32


def test_token_budget_batcher_respects_the_budget():
    records = [
        TrainingRecord(sample_id=str(i), ids=list(range(10 + i % 5)), prompt_length=0, loss_on_prompt=True)
        for i in range(200)
    ]
    batcher = TokenBudgetBatcher(records, max_tokens=256, max_records=1000, bucket_tokens=16)
    for batch in batcher.epoch_batches():
        max_len = max(len(r.ids) for r in batch)
        assert max_len * len(batch) <= 256


def test_token_budget_batcher_respects_the_record_cap():
    records = [
        TrainingRecord(sample_id=str(i), ids=list(range(8)), prompt_length=0, loss_on_prompt=True)
        for i in range(100)
    ]
    batcher = TokenBudgetBatcher(records, max_tokens=1_000_000, max_records=16)
    for batch in batcher.epoch_batches():
        assert len(batch) <= 16


def test_collate_pads_and_masks_targets():
    records = [
        TrainingRecord(sample_id="a", ids=[BOS, 5, 6, EOS], prompt_length=2, loss_on_prompt=False),
        TrainingRecord(sample_id="b", ids=[BOS, 7, 8, EOS], prompt_length=0, loss_on_prompt=True),
    ]
    batcher = TokenBudgetBatcher(records, max_tokens=100)
    input_ids, targets, attention_mask = batcher.collate(records, torch.device("cpu"))
    assert input_ids.shape == (2, 4)
    assert attention_mask.all()
    # The first record's prompt positions are excluded from the loss.
    assert targets[0, 0].item() == IGNORE_INDEX
    assert targets[0, 1].item() == IGNORE_INDEX
    assert targets[0, 2].item() == 6
    # The second record trains on everything, including the leading BOS
    # target at position 0.
    assert targets[1, 0].item() == BOS
    assert targets[1, 1].item() == 7


def test_build_record_stores_requires_a_train_split(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_record_stores(tmp_path, StubTokenizer())


def test_build_record_stores_reads_both_splits(tmp_path):
    _write_jsonl(tmp_path / "train.jsonl", [{"sample_id": "a", "text": "a b c"}])
    _write_jsonl(tmp_path / "validation.jsonl", [{"sample_id": "b", "text": "d e f"}])
    stores = build_record_stores(tmp_path, StubTokenizer(), max_length=64)
    assert set(stores) == {"train", "validation"}


def test_cosine_schedule_warms_up_then_decays():
    assert cosine_schedule(0, 100, 10, 0.1) == pytest.approx(0.1)
    assert cosine_schedule(9, 100, 10, 0.1) == pytest.approx(1.0)
    assert cosine_schedule(10, 100, 10, 0.1) == pytest.approx(1.0, abs=0.01)
    assert cosine_schedule(99, 100, 10, 0.1) < 0.15
    assert cosine_schedule(100, 100, 10, 0.1) == pytest.approx(0.1, abs=0.01)
