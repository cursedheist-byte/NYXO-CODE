"""Scalable exact and MinHash near-duplicate detection for code samples."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

try:  # NumPy is already a NYXO training dependency; keep a safe fallback.
    import numpy as _np
except Exception:  # pragma: no cover - optional acceleration
    _np = None

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")
SHINGLE_SIZE = 7
NUM_PERMUTATIONS = 64
BAND_ROWS = 4
MAX_SHINGLES = 4096
MAX_CANDIDATE_PAIRS = 200_000
_SIGNATURE_SEED = 0x4E59584F


def _permutation_coefficients() -> tuple[tuple[int, ...], tuple[int, ...]]:
    state = _SIGNATURE_SEED
    multipliers: list[int] = []
    adders: list[int] = []
    for _ in range(NUM_PERMUTATIONS):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        multipliers.append(state | 1)
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        adders.append(state)
    return tuple(multipliers), tuple(adders)


_PERMUTATION_A, _PERMUTATION_B = _permutation_coefficients()


@dataclass(frozen=True)
class SimilarSample:
    sample_id: str
    text: str
    content_sha256: str


class _ShingleSet:
    def __init__(self, text: str) -> None:
        tokens = TOKEN_PATTERN.findall(text.lower())
        if len(tokens) < SHINGLE_SIZE:
            shingles = {" ".join(tokens)} if tokens else set()
        else:
            shingles = {
                " ".join(tokens[index : index + SHINGLE_SIZE])
                for index in range(len(tokens) - SHINGLE_SIZE + 1)
            }
        if len(shingles) > MAX_SHINGLES:
            step = len(shingles) / MAX_SHINGLES
            ordered = sorted(shingles)
            shingles = {ordered[int(index * step)] for index in range(MAX_SHINGLES)}
        self.shingles = shingles

    @property
    def jaccard(self) -> int:
        return len(self.shingles)

    def similarity(self, other: "_ShingleSet") -> float:
        if not self.shingles and not other.shingles:
            return 1.0
        if not self.shingles or not other.shingles:
            return 0.0
        intersection = len(self.shingles & other.shingles)
        union = len(self.shingles | other.shingles)
        return intersection / union if union else 0.0


def _base_hashes(shingles: Iterable[str]) -> list[int]:
    return [
        int.from_bytes(
            hashlib.blake2b(shingle.encode("utf-8"), digest_size=8, person=b"nyxoshin").digest(),
            "big",
        )
        for shingle in shingles
    ]


def _fast_permutation_minimums(hashes: list[int]) -> list[int]:
    if not hashes:
        return [0] * NUM_PERMUTATIONS
    if _np is not None:
        values = _np.asarray(hashes, dtype=_np.uint64)
        multipliers = _np.asarray(_PERMUTATION_A, dtype=_np.uint64)
        adders = _np.asarray(_PERMUTATION_B, dtype=_np.uint64)
        signature: list[int] = []
        for start in range(0, NUM_PERMUTATIONS, 8):
            block = values[:, None] * multipliers[start : start + 8] + adders[start : start + 8]
            signature.extend(int(value) for value in block.min(axis=0))
        return signature
    mask = (1 << 64) - 1
    signature = []
    for seed_index in range(NUM_PERMUTATIONS):
        multiplier = _PERMUTATION_A[seed_index]
        adder = _PERMUTATION_B[seed_index]
        signature.append(min(((value * multiplier + adder) & mask) for value in hashes))
    return signature


def minhash_signature(text: str) -> list[int]:
    shingles = _ShingleSet(text).shingles
    if not shingles:
        return [0] * NUM_PERMUTATIONS
    return _fast_permutation_minimums(_base_hashes(shingles))


def band_hashes(signature: Sequence[int]) -> list[str]:
    bands: list[str] = []
    for band_index in range(0, NUM_PERMUTATIONS, BAND_ROWS):
        chunk = signature[band_index : band_index + BAND_ROWS]
        payload = ",".join(str(value) for value in chunk)
        bands.append(hashlib.blake2b(payload.encode("ascii"), digest_size=8).hexdigest())
    return bands


def similarity_of_texts(first: str, second: str) -> float:
    return _ShingleSet(first).similarity(_ShingleSet(second))


def signature_bundle(text: str) -> dict[str, object]:
    signature = minhash_signature(text)
    return {"signature": signature, "bands": band_hashes(signature)}


def near_duplicate_pairs(
    samples: Iterable[SimilarSample],
    *,
    threshold: float = 0.9,
    max_pairs: int = MAX_CANDIDATE_PAIRS,
) -> list[tuple[str, str, float]]:
    """Find likely near-duplicates using banded MinHash and exact verification."""

    ordered = list(samples)
    if len(ordered) < 2:
        return []
    by_id = {sample.sample_id: sample for sample in ordered}
    shingle_sets = {sample.sample_id: _ShingleSet(sample.text) for sample in ordered}
    signatures = {
        sample.sample_id: minhash_signature(sample.text) for sample in ordered
    }
    buckets: dict[str, list[str]] = defaultdict(list)
    for sample in ordered:
        for band in band_hashes(signatures[sample.sample_id]):
            buckets[band].append(sample.sample_id)
    candidate_ids: set[tuple[str, str]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        for index, first in enumerate(members):
            for second in members[index + 1 :]:
                if first == second:
                    continue
                pair = (first, second) if first < second else (second, first)
                candidate_ids.add(pair)
                if len(candidate_ids) >= max_pairs:
                    break
            if len(candidate_ids) >= max_pairs:
                break
        if len(candidate_ids) >= max_pairs:
            break
    pairs: list[tuple[str, str, float]] = []
    connections: dict[str, int] = defaultdict(int)
    for first, second in sorted(candidate_ids):
        if connections[first] >= 5 or connections[second] >= 5:
            continue
        if by_id[first].content_sha256 == by_id[second].content_sha256:
            continue
        similarity = shingle_sets[first].similarity(shingle_sets[second])
        if similarity >= threshold:
            pairs.append((first, second, round(similarity, 4)))
            connections[first] += 1
            connections[second] += 1
    return pairs


def exact_duplicate_groups(samples: Iterable[SimilarSample]) -> list[list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for sample in samples:
        groups[sample.content_sha256].append(sample.sample_id)
    return [members for members in groups.values() if len(members) > 1]