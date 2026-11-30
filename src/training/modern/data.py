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

The tokenised corpus is stored in **packed numpy arrays** rather than Python
lists. The first implementation kept one Python list of ints per record and
needed 9.7 GB of RAM for a 527k-record corpus; the packed form stores the
same tokens in a single ``uint16`` array, which is 2 bytes per token and
roughly twenty times smaller. This matters because the corpus, the token
array and the model all have to fit in RAM at the same time.

The batcher yields ``(input_ids, targets, attention_mask)`` triples with the
same conventions as the rest of the project: BOS at the start, EOS at the
end, and ``-100`` in the target positions that must not contribute to the
loss.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch

BOS = 2
EOS = 3
PAD = 0
IGNORE_INDEX = -100

MAX_TOKEN_ID = 65535  # uint16 range; the Phase-8 vocabulary is 32,768


def _cache_paths(
    source: Path,
    tokenizer,
    max_length: int,
    cache_dir: str | Path | None,
) -> tuple[Path, Path] | None:
    """Return the cache file paths for a corpus, or ``None`` when disabled.

    The key covers the source file's size and modification time, the
    tokenizer version and the maximum sequence length, so a rebuilt corpus
    or a different vocabulary lands on a different cache file.

    The key has to be part of the *file name*. It used to be applied with
    ``Path.with_suffix``, which replaces the last dotted component - so
    ``train.<key>`` became ``train`` and every corpus and every tokenizer
    shared one cache file. A stale cache was then loaded silently, and a run
    on a new vocabulary would have trained on token ids produced by the old
    one. The key is now appended with ``with_name``, which keeps it.
    """

    if cache_dir is None:
        return None
    stat = source.stat()
    version = getattr(tokenizer, "version", None) or getattr(
        getattr(tokenizer, "config", None), "version", "unknown"
    )
    key = hashlib.sha256(
        f"{source.resolve()}|{stat.st_size}|{int(stat.st_mtime)}|{version}|{max_length}".encode()
    ).hexdigest()[:16]
    base = Path(cache_dir) / f"{source.stem}.{key}"
    return (
        base.with_name(f"{base.name}.tokens.npy"),
        base.with_name(f"{base.name}.meta.npz"),
    )


@dataclass
class TrainingRecord:
    """A single tokenised training example."""

    sample_id: str
    ids: list[int]
    prompt_length: int
    loss_on_prompt: bool


class TokenizedCorpus:
    """A packed, tokenised corpus backed by numpy arrays.

    ``tokens`` holds every token of every record back to back;
    ``offsets`` has one more entry than there are records, so record ``i``
    occupies ``tokens[offsets[i]:offsets[i + 1]]``.
    """

    def __init__(
        self,
        tokens: np.ndarray,
        offsets: np.ndarray,
        prompt_lengths: np.ndarray,
        loss_on_prompt: np.ndarray,
        sample_ids: list[str],
    ) -> None:
        self.tokens = tokens
        self.offsets = offsets
        self.prompt_lengths = prompt_lengths
        self.loss_on_prompt = loss_on_prompt
        self.sample_ids = sample_ids

    def __len__(self) -> int:
        return len(self.sample_ids)

    def lengths(self) -> np.ndarray:
        return (self.offsets[1:] - self.offsets[:-1]).astype(np.int64)

    def record(self, index: int) -> TrainingRecord:
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        return TrainingRecord(
            sample_id=self.sample_ids[index],
            ids=self.tokens[start:end].tolist(),
            prompt_length=int(self.prompt_lengths[index]),
            loss_on_prompt=bool(self.loss_on_prompt[index]),
        )

    def token_count(self) -> int:
        return int(self.tokens.shape[0])

    @classmethod
    def load(
        cls,
        path: str | Path,
        tokenizer,
        max_length: int = 2048,
        chunk_size: int = 20_000,
        cache_dir: str | Path | None = None,
    ) -> "TokenizedCorpus":
        """Read a JSONL file and tokenise it into packed arrays.

        The file is processed in chunks so that the raw records and the raw
        text never exist in memory in full: only the packed token array and
        a small metadata table are retained.

        When ``cache_dir`` is given the tokenised corpus is written there and
        reused on the next run. Tokenising a 1.6 GB corpus takes several
        minutes, and a training run that is interrupted and restarted should
        not have to pay that cost twice.
        """

        source = Path(path)
        cache_paths = _cache_paths(source, tokenizer, max_length, cache_dir)
        if cache_paths is not None:
            tokens_path, meta_path = cache_paths
            if tokens_path.exists() and meta_path.exists():
                try:
                    return cls._from_cache(tokens_path, meta_path)
                except Exception:  # pragma: no cover - a damaged cache is not fatal
                    pass

        corpus = cls._load_uncached(source, tokenizer, max_length, chunk_size)
        if cache_paths is not None:
            tokens_path, meta_path = cache_paths
            try:
                tokens_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(tokens_path, corpus.tokens)
                np.savez(meta_path, offsets=corpus.offsets, prompt_lengths=corpus.prompt_lengths,
                         loss_on_prompt=corpus.loss_on_prompt, sample_ids=np.asarray(corpus.sample_ids, dtype=object))
            except Exception:  # pragma: no cover - caching is an optimisation
                pass
        return corpus

    @classmethod
    def _from_cache(cls, tokens_path: Path, meta_path: Path) -> "TokenizedCorpus":
        tokens = np.load(tokens_path, mmap_mode="r")
        meta = np.load(meta_path, allow_pickle=True)
        return cls(
            tokens=np.asarray(tokens),
            offsets=meta["offsets"],
            prompt_lengths=meta["prompt_lengths"],
            loss_on_prompt=meta["loss_on_prompt"],
            sample_ids=list(meta["sample_ids"]),
        )

    @classmethod
    def _load_uncached(
        cls,
        source: Path,
        tokenizer,
        max_length: int,
        chunk_size: int,
    ) -> "TokenizedCorpus":
        token_chunks: list[np.ndarray] = []
        chunk_offsets: list[np.ndarray] = []
        prompt_lengths: list[np.ndarray] = []
        loss_flags: list[np.ndarray] = []
        sample_ids: list[str] = []

        def flush(records: list[dict[str, Any]]) -> None:
            if not records:
                return
            prompts: list[str] = []
            responses: list[str] = []
            plain: list[str] = []
            kinds: list[str] = []
            for raw in records:
                if raw.get("ids"):
                    prompts.append("")
                    responses.append("")
                    plain.append("")
                    kinds.append("ids")
                elif raw.get("prompt") is not None and raw.get("response") is not None:
                    prompts.append(raw["prompt"])
                    responses.append(raw["response"])
                    plain.append("")
                    kinds.append("instruction")
                else:
                    text = raw.get("text")
                    prompts.append("")
                    responses.append("")
                    plain.append(text if isinstance(text, str) else "")
                    kinds.append("text" if isinstance(text, str) else "skip")

            prompt_ids = tokenizer.encode_batch(prompts)
            response_ids = tokenizer.encode_batch(responses)
            plain_ids = tokenizer.encode_batch(plain)

            chunk_tokens: list[np.ndarray] = []
            offsets = [0]
            chunk_prompt: list[int] = []
            chunk_loss: list[bool] = []
            kept_ids: list[str] = []
            for index, (raw, kind) in enumerate(zip(records, kinds)):
                if kind == "ids":
                    ids = [int(i) for i in raw["ids"]]
                    prompt_length = int(raw.get("prompt_length", 0))
                    loss_on_prompt = bool(raw.get("loss_on_prompt", True))
                elif kind == "instruction":
                    ids = [BOS] + list(prompt_ids[index]) + list(response_ids[index]) + [EOS]
                    prompt_length = 1 + len(prompt_ids[index])
                    loss_on_prompt = False
                elif kind == "text":
                    ids = list(plain_ids[index])
                    prompt_length = 0
                    loss_on_prompt = True
                else:
                    continue

                if len(ids) < 4:
                    continue
                ids = ids[:max_length]
                if len(ids) < 4:
                    continue
                if ids[0] != BOS:
                    ids = [BOS] + ids[:-1]
                if ids[-1] != EOS:
                    ids = ids[:-1] + [EOS]
                if max(ids) > MAX_TOKEN_ID:
                    continue

                chunk_tokens.append(np.asarray(ids, dtype=np.uint16))
                offsets.append(offsets[-1] + len(ids))
                chunk_prompt.append(min(prompt_length, len(ids)))
                chunk_loss.append(loss_on_prompt)
                kept_ids.append(str(raw.get("sample_id", f"{source.name}:{index}")))

            if not chunk_tokens:
                return
            token_chunks.append(np.concatenate(chunk_tokens))
            chunk_offsets.append(np.asarray(offsets, dtype=np.int64))
            prompt_lengths.append(np.asarray(chunk_prompt, dtype=np.int32))
            loss_flags.append(np.asarray(chunk_loss, dtype=bool))
            sample_ids.extend(kept_ids)

        records: list[dict[str, Any]] = []
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
                if len(records) >= chunk_size:
                    flush(records)
                    records = []
        flush(records)

        if not token_chunks:
            raise ValueError(f"no usable records found in {source}")

        tokens = np.concatenate(token_chunks)
        # Convert per-chunk local offsets into one global offset array. The
        # first chunk contributes its full local offsets (n0 + 1 entries);
        # every later chunk contributes only the offsets that start a new
        # record, shifted to its global position.
        sizes = np.asarray([int(chunk.shape[0]) for chunk in token_chunks], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        offset_parts: list[np.ndarray] = [chunk_offsets[0]]
        for index in range(1, len(chunk_offsets)):
            offset_parts.append(chunk_offsets[index][1:] + starts[index])
        offsets = np.concatenate(offset_parts)

        return cls(
            tokens=tokens,
            offsets=offsets,
            prompt_lengths=np.concatenate(prompt_lengths),
            loss_on_prompt=np.concatenate(loss_flags),
            sample_ids=sample_ids,
        )


class RecordStore:
    """Compatibility wrapper around :class:`TokenizedCorpus`.

    The Phase-7 scripts and tests expect a ``records`` list. This exposes the
    same interface over the packed representation so that both the old and
    the new pipelines can share the loader.
    """

    def __init__(
        self,
        path: str | Path,
        tokenizer,
        max_length: int = 2048,
        cache: bool = True,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.corpus = TokenizedCorpus.load(
            path, tokenizer, max_length=max_length, cache_dir=cache_dir
        )

    @property
    def records(self) -> list[TrainingRecord]:
        return [self.corpus.record(i) for i in range(len(self.corpus))]

    def __len__(self) -> int:
        return len(self.corpus)

    def token_count(self) -> int:
        return self.corpus.token_count()


def _build_targets(
    record_ids: np.ndarray, prompt_lengths: np.ndarray, loss_on_prompt: np.ndarray
) -> np.ndarray:
    """Return the next-token targets for a batch: -100 where the target is ignored.

    Position ``t`` predicts the token at ``t + 1``. This is the standard
    causal-language-modelling convention and it is the same one the Phase-7
    stack used (``src/model/training.py`` builds ``input_ids = padded[:, :-1]``
    and ``targets = padded[:, 1:]``).

    Getting this wrong is silent and catastrophic. An earlier version of this
    function returned ``record_ids`` unchanged, so the model was trained to
    predict the token it had just been given. Because the modern config ties
    the LM head to the token embedding and scales the embedding by
    ``sqrt(embedding_dim)``, the logit of the *input* token is
    ``||emb(x)||^2 * embedding_dim`` - about 236 at initialisation - so the
    copy task is solvable before training starts. The training loss collapsed
    to 1e-4 within two hundred steps while the model learned nothing about
    language. See ``scripts/diagnose_loss_shift.py`` for the measurement and
    ``docs/CONTINUOUS_TRAINING_LOG.md`` entry 5 for the full account.

    The prompt mask follows the shift: the token predicted at position ``t``
    is ``ids[t + 1]``, and that token belongs to the prompt when
    ``t + 1 < prompt_length``. The boundary therefore sits one position
    earlier than it would without the shift, which is what makes the first
    response token supervised - it is predicted from the last prompt token.
    """

    ids = record_ids.astype(np.int64)
    targets = np.full(ids.shape, IGNORE_INDEX, dtype=np.int64)
    targets[:, :-1] = ids[:, 1:]

    positions = np.arange(targets.shape[1])[None, :]
    predicted_position = positions + 1
    prompt = prompt_lengths[:, None]
    ignore = (~loss_on_prompt[:, None]) & (predicted_position < prompt)
    targets[ignore] = IGNORE_INDEX
    return targets


class TokenBudgetBatcher:
    """Forms batches that fill a token budget with records of similar length.

    Records are grouped into length buckets so that a batch is padded to
    roughly the length of its longest member. The bucket width is the
    padding trade-off: a wide bucket mixes short and long records and
    wastes compute, a narrow one keeps batches homogeneous. Measured on
    the multi-language corpus (638,778 records, mean length 251) with a
    32,768-token budget:

    ======  ===========  ======
    bucket   padding      batches
    ======  ===========  ======
    64        10.7 %      5,521
    128       20.1 %      6,160
    256       35.5 %      7,627
    ======  ===========  ======

    So 64 is the default.
    """
    """Groups records into batches under a token budget."""

    def __init__(
        self,
        records: Sequence[TrainingRecord] | TokenizedCorpus,
        max_tokens: int = 8192,
        max_records: int = 64,
        bucket_tokens: int = 64,
        seed: int = 1337,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.corpus = records if isinstance(records, TokenizedCorpus) else None
        self.records = list(records) if self.corpus is None else []
        self.max_tokens = max_tokens
        self.max_records = max_records
        self.bucket_tokens = bucket_tokens
        self.seed = seed
        self.random = random.Random(seed)
        self._length_cache: np.ndarray | None = None

    def _lengths(self) -> np.ndarray:
        if self._length_cache is None:
            if self.corpus is not None:
                self._length_cache = self.corpus.lengths()
            else:
                self._length_cache = np.asarray(
                    [len(r.ids) for r in self.records], dtype=np.int64
                )
        return self._length_cache

    def _batches(self) -> list[np.ndarray]:
        lengths = self._lengths()
        order = np.argsort(lengths, kind="stable")
        buckets: dict[int, list[int]] = {}
        for index in order:
            buckets.setdefault(int(lengths[index]) // self.bucket_tokens, []).append(int(index))

        batches: list[np.ndarray] = []
        for key in sorted(buckets):
            group = buckets[key]
            self.random.shuffle(group)
            current: list[int] = []
            current_max = 0
            for index in group:
                candidate_max = max(current_max, int(lengths[index]))
                projected = candidate_max * (len(current) + 1)
                if current and (projected > self.max_tokens or len(current) >= self.max_records):
                    batches.append(np.asarray(current, dtype=np.int64))
                    current = [index]
                    current_max = int(lengths[index])
                else:
                    current.append(index)
                    current_max = candidate_max
            if current:
                batches.append(np.asarray(current, dtype=np.int64))
        self.random.shuffle(batches)
        return batches

    def epoch_batches(self, epoch: int = 0) -> Iterator[np.ndarray]:
        """Yield the batches of one epoch.

        The shuffle depends on the epoch index, so a second pass over the
        corpus sees the records in a different order. Without this every
        epoch would replay the identical batch order, which turns the
        second epoch into a duplicate of the first rather than a fresh
        pass.
        """

        if epoch:
            self.random = random.Random(self.seed + epoch)
        yield from self._batches()

    def collate(
        self, batch: np.ndarray | Sequence[int], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = np.asarray(batch, dtype=np.int64)
        lengths = self._lengths()[indices]
        max_len = int(lengths.max())

        input_ids = np.full((indices.shape[0], max_len), PAD, dtype=np.int64)
        attention = np.zeros((indices.shape[0], max_len), dtype=bool)
        if self.corpus is not None:
            for row, index in enumerate(indices):
                start = int(self.corpus.offsets[index])
                end = int(self.corpus.offsets[index + 1])
                length = end - start
                input_ids[row, :length] = self.corpus.tokens[start:end]
                attention[row, :length] = True
            prompt_lengths = self.corpus.prompt_lengths[indices]
            loss_on_prompt = self.corpus.loss_on_prompt[indices]
        else:
            for row, index in enumerate(indices):
                ids = self.records[index].ids
                length = len(ids)
                input_ids[row, :length] = ids
                attention[row, :length] = True
            prompt_lengths = np.asarray(
                [
                    min(self.records[index].prompt_length, len(self.records[index].ids))
                    for index in indices
                ],
                dtype=np.int32,
            )
            loss_on_prompt = np.asarray(
                [self.records[index].loss_on_prompt for index in indices], dtype=bool
            )

        targets = _build_targets(input_ids, prompt_lengths, loss_on_prompt)
        targets[targets == PAD] = IGNORE_INDEX

        return (
            torch.from_numpy(input_ids).to(device=device, dtype=torch.long),
            torch.from_numpy(targets).to(device=device, dtype=torch.long),
            torch.from_numpy(attention).to(device=device, dtype=torch.bool),
        )


def build_record_stores(
    dataset_dir: str | Path,
    tokenizer,
    max_length: int = 2048,
    splits: Sequence[str] = ("train", "validation"),
    cache_dir: str | Path | None = None,
) -> dict[str, RecordStore]:
    stores: dict[str, RecordStore] = {}
    base = Path(dataset_dir)
    for split in splits:
        path = base / f"{split}.jsonl"
        if path.exists():
            stores[split] = RecordStore(
                path, tokenizer, max_length=max_length, cache_dir=cache_dir
            )
    if "train" not in stores:
        raise FileNotFoundError(f"no train split found in {base}")
    return stores
