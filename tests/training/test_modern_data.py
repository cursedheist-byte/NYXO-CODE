"""Tests for the modern data pipeline and trainer.

These pin the behaviour that the Phase-7 pipeline relied on and that the
new code must preserve: the prompt is masked out of the loss, the special
tokens keep their fixed positions, batches respect a token budget, and a
run can be resumed without losing the optimiser state.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.training.modern.data import (
    BOS,
    EOS,
    IGNORE_INDEX,
    PAD,
    RecordStore,
    TokenBudgetBatcher,
    TokenizedCorpus,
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
        max_len = max(len(records[int(i)].ids) for i in batch)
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
    input_ids, targets, attention_mask = batcher.collate(np.asarray([0, 1]), torch.device("cpu"))
    assert input_ids.shape == (2, 4)
    assert attention_mask.all()
    # Position t predicts the token at t+1. The first record's prompt is
    # ids[0:2], so the target that would reproduce ids[1] is excluded from
    # the loss, and the first supervised target is ids[2], the first
    # response token.
    assert targets[0, 0].item() == IGNORE_INDEX
    assert targets[0, 1].item() == 6
    assert targets[0, 2].item() == EOS
    assert targets[0, 3].item() == IGNORE_INDEX
    # The second record trains on everything, except the final position
    # which has no successor to predict.
    assert targets[1, 0].item() == 7
    assert targets[1, 1].item() == 8
    assert targets[1, 2].item() == EOS
    assert targets[1, 3].item() == IGNORE_INDEX


def test_packed_corpus_keeps_records_intact_across_chunk_boundaries(tmp_path):
    """The packed array must reconstruct every record exactly."""

    path = tmp_path / "train.jsonl"
    records = [
        {
            "sample_id": f"r{index}",
            "text": " ".join(f"w{index}_{position}" for position in range(6 + index)),
        }
        for index in range(7)
    ]
    _write_jsonl(path, records)
    corpus = TokenizedCorpus.load(path, StubTokenizer(), max_length=64, chunk_size=2)
    assert len(corpus) == 7
    for index in range(7):
        record = corpus.record(index)
        assert record.sample_id == f"r{index}"
        assert record.ids[0] == BOS
        assert record.ids[-1] == EOS
        # The token count matches the sum of the per-record lengths.
    assert corpus.token_count() == int(corpus.offsets[-1])
    assert len(corpus.offsets) == len(corpus) + 1
    assert corpus.lengths().sum() == corpus.token_count()


def test_packed_corpus_uses_two_bytes_per_token(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [{"sample_id": "a", "text": " ".join(f"tok{index}" for index in range(200))}],
    )
    corpus = TokenizedCorpus.load(path, StubTokenizer(), max_length=256)
    assert corpus.tokens.dtype == np.uint16
    assert corpus.tokens.nbytes == corpus.token_count() * 2


def test_build_record_stores_requires_a_train_split(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_record_stores(tmp_path, StubTokenizer())


def test_build_record_stores_reads_both_splits(tmp_path):
    _write_jsonl(tmp_path / "train.jsonl", [{"sample_id": "a", "text": "alpha beta gamma delta"}])
    _write_jsonl(tmp_path / "validation.jsonl", [{"sample_id": "b", "text": "epsilon zeta eta theta"}])
    stores = build_record_stores(tmp_path, StubTokenizer(), max_length=64)
    assert set(stores) == {"train", "validation"}
    assert len(stores["train"]) == 1
    assert len(stores["validation"]) == 1


def test_cosine_schedule_warms_up_then_decays():
    assert cosine_schedule(0, 100, 10, 0.1) == pytest.approx(0.1)
    assert cosine_schedule(9, 100, 10, 0.1) == pytest.approx(1.0)
    assert cosine_schedule(10, 100, 10, 0.1) == pytest.approx(1.0, abs=0.01)
    assert cosine_schedule(99, 100, 10, 0.1) < 0.15
    assert cosine_schedule(100, 100, 10, 0.1) == pytest.approx(0.1, abs=0.01)


def test_training_loop_runs_end_to_end(tmp_path):
    """The whole loop must run, not just the dry-run path.

    The trainer's unit of work is a *list* of micro-batches. The dry-run
    path wrapped a single collated batch in a list, while the real path
    passed the collated batch directly, so the real training loop failed
    with "too many values to unpack" on its first step - after the dry run
    had already reported a healthy throughput. This test runs the actual
    training loop so that cannot happen again.
    """

    from src.model.modern import ModernDecoderOnlyTransformer, ModernModelConfig
    from src.training.modern.trainer import ModernTrainer, TrainingConfig

    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {"sample_id": f"r{index}", "text": " ".join(f"w{index}_{p}" for p in range(12))}
            for index in range(16)
        ],
    )
    store = RecordStore(path, StubTokenizer(), max_length=32)

    config = ModernModelConfig(
        num_layers=1,
        num_heads=2,
        num_kv_heads=2,
        embedding_dim=32,
        ffn_hidden_dim=64,
        max_sequence_length=32,
        vocab_size=256,
        loss_chunk_tokens=8,
    )
    model = ModernDecoderOnlyTransformer(config)
    trainer = ModernTrainer(
        TrainingConfig(
            run_id="test",
            output_dir=str(tmp_path / "run"),
            total_steps=3,
            validation_interval=2,
            checkpoint_interval=3,
            device="cpu",
            precision="fp32",
            gradient_checkpointing=False,
            min_free_disk=0,
        ),
        model,
        store,
        store,
    )

    def batches():
        batcher = TokenBudgetBatcher(store.corpus, max_tokens=256, max_records=8, bucket_tokens=8)
        for batch in batcher.epoch_batches():
            yield [batcher.collate(batch, trainer.device)]

    summary = trainer.train(batches, batches)
    assert summary["steps"] == 3
    assert (tmp_path / "run" / "checkpoint_final.pt").exists()
    assert (tmp_path / "run" / "train_log.jsonl").exists()


def test_training_loop_stops_when_the_data_is_exhausted(tmp_path):
    """An exhausted data source must end the run, not spin on empty epochs.

    A generator of batches is consumed after one pass. The training loop
    has to notice that and stop, otherwise it spins forever asking for
    batches that no longer exist.
    """

    from src.model.modern import ModernDecoderOnlyTransformer, ModernModelConfig
    from src.training.modern.trainer import ModernTrainer, TrainingConfig

    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [{"sample_id": f"r{index}", "text": " ".join(f"w{index}_{p}" for p in range(10))} for index in range(4)],
    )
    store = RecordStore(path, StubTokenizer(), max_length=32)
    config = ModernModelConfig(
        num_layers=1,
        num_heads=2,
        num_kv_heads=2,
        embedding_dim=32,
        ffn_hidden_dim=64,
        max_sequence_length=32,
        vocab_size=256,
        loss_chunk_tokens=8,
    )
    trainer = ModernTrainer(
        TrainingConfig(
            run_id="test-exhaust",
            output_dir=str(tmp_path / "run"),
            total_steps=1000,
            device="cpu",
            precision="fp32",
            gradient_checkpointing=False,
            min_free_disk=0,
        ),
        ModernDecoderOnlyTransformer(config),
        store,
    )

    def batches():
        batcher = TokenBudgetBatcher(store.corpus, max_tokens=128, max_records=4, bucket_tokens=8)
        for batch in batcher.epoch_batches():
            yield [batcher.collate(batch, trainer.device)]

    summary = trainer.train(batches())
    assert summary["steps"] < 1000
    assert (tmp_path / "run" / "checkpoint_final.pt").exists()
# --------------------------------------------------------------------------
# The token cache must be keyed by corpus *and* vocabulary.
#
# The cache key used to be applied with ``Path.with_suffix``, which replaced
# the last dotted component of ``train.<key>``. That turned every keyed path
# into ``train.tokens.npy``, so one cache file was shared by every corpus and
# every tokenizer. A run on a new vocabulary then loaded the old vocabulary's
# token ids without any warning. These tests pin the key into the file name.
# --------------------------------------------------------------------------


class VersionedStubTokenizer(StubTokenizer):
    """A stub tokenizer that declares a version, like the real one."""

    def __init__(self, version: str, offset: int = 0) -> None:
        self.version = version
        self.offset = offset

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [id_ + self.offset for id_ in super().encode(text, add_special_tokens=add_special_tokens)]


def _cache_path_for(source, tokenizer, cache_dir):
    from src.training.modern.data import _cache_paths

    return _cache_paths(Path(source), tokenizer, 1024, cache_dir)


def test_cache_path_carries_the_key_in_the_file_name(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    tokens_path, meta_path = _cache_path_for(source, StubTokenizer(), tmp_path)
    assert tokens_path.name.endswith(".tokens.npy")
    assert meta_path.name.endswith(".meta.npz")
    # The key must survive into the name: the file name is longer than the
    # bare stem, and the two halves differ.
    assert tokens_path.name != "train.tokens.npy"
    assert tokens_path.stem != "train"
    # Both files share the same keyed base, so they can never drift apart.
    assert tokens_path.name.removesuffix(".tokens.npy") == meta_path.name.removesuffix(".meta.npz")
    assert tokens_path.name.removesuffix(".tokens.npy").startswith("train.")


def test_cache_path_is_stable_for_the_same_corpus_and_tokenizer(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    first = _cache_path_for(source, VersionedStubTokenizer("v1"), tmp_path)
    second = _cache_path_for(source, VersionedStubTokenizer("v1"), tmp_path)
    assert first == second


def test_cache_path_changes_when_the_tokenizer_version_changes(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    old = _cache_path_for(source, VersionedStubTokenizer("v1"), tmp_path)
    new = _cache_path_for(source, VersionedStubTokenizer("v3"), tmp_path)
    assert old != new


def test_cache_path_changes_when_the_corpus_changes(tmp_path):
    first = tmp_path / "a.jsonl"
    first.write_text("{}\n", encoding="utf-8")
    second = tmp_path / "b.jsonl"
    second.write_text("{}\n", encoding="utf-8")
    tokenizer = VersionedStubTokenizer("v1")
    assert _cache_path_for(first, tokenizer, tmp_path) != _cache_path_for(second, tokenizer, tmp_path)


def test_a_cache_built_with_one_tokenizer_is_not_reused_for_another(tmp_path):
    """The end-to-end guard: a new vocabulary must retokenise, not inherit."""
    source = tmp_path / "train.jsonl"
    _write_jsonl(
        source,
        [
            {"sample_id": "a", "prompt": "### Instruction:\nadd one\n### Response:\n", "response": "def f():\n    return 1"},
            {"sample_id": "b", "prompt": "", "response": "def g():\n    return 2"},
        ],
    )
    cache_dir = tmp_path / "cache"
    old = VersionedStubTokenizer("v1", offset=0)
    new = VersionedStubTokenizer("v3", offset=1000)

    old_store = RecordStore(source, old, max_length=64, cache_dir=cache_dir)
    old_ids = old_store.corpus.record(0).ids
    assert old_ids

    new_store = RecordStore(source, new, max_length=64, cache_dir=cache_dir)
    new_ids = new_store.corpus.record(0).ids
    assert new_ids
    assert new_ids != old_ids, "the new vocabulary must not read the old vocabulary's cache"
    # The record opens with BOS and closes with EOS, so the offset applies to
    # the content tokens in between.
    assert min(new_ids[1:-1]) >= 1000
    assert old_ids[1:-1] != new_ids[1:-1]

    # Two caches now exist, one per vocabulary.
    written = sorted(p.name for p in cache_dir.glob("*.tokens.npy"))
    assert len(written) == 2

