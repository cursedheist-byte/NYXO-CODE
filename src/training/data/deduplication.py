"""Exact and lightweight near-duplicate detection."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any, Iterable

from .preprocessing import PreparedSample


@dataclass(frozen=True)
class DeduplicationConfig:
    near_duplicate_threshold: float = 0.92
    normalize_whitespace_for_code: bool = True
    exclude_exact_duplicates: bool = False
    exclude_near_duplicates: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.near_duplicate_threshold <= 1.0:
            raise ValueError("near_duplicate_threshold must be in (0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DuplicateDecision:
    sample_id: str
    kept_sample_id: str
    duplicate_type: str
    similarity: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DeduplicationResult:
    retained_samples: tuple[PreparedSample, ...]
    excluded_samples: tuple[PreparedSample, ...]
    sample_to_group: dict[str, str]
    exact_groups: tuple[tuple[str, ...], ...]
    near_duplicate_pairs: tuple[tuple[str, str, float], ...]
    decisions: tuple[DuplicateDecision, ...]

    def group_for(self, sample_id: str) -> str:
        return self.sample_to_group[sample_id]

    def to_dict(self) -> dict[str, Any]:
        return {
            "retained_sample_ids": [sample.sample_id for sample in self.retained_samples],
            "excluded_sample_ids": [sample.sample_id for sample in self.excluded_samples],
            "sample_to_group": self.sample_to_group,
            "exact_groups": [list(group) for group in self.exact_groups],
            "near_duplicate_pairs": [list(pair) for pair in self.near_duplicate_pairs],
            "decisions": [decision.to_dict() for decision in self.decisions],
        }


class _UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, first: str, second: str) -> None:
        first_root, second_root = self.find(first), self.find(second)
        if first_root != second_root:
            self.parent[max(first_root, second_root)] = min(first_root, second_root)


def _is_code(sample: PreparedSample) -> bool:
    language = str(sample.metadata.get("programming_language", "none"))
    return language not in {"", "none", "unknown", "unclassified"}


def _similarity_text(sample: PreparedSample, config: DeduplicationConfig) -> str:
    text = sample.text
    if config.normalize_whitespace_for_code and _is_code(sample):
        return re.sub(r"\s+", " ", text).strip()
    return text


def _group_id(sample_ids: Iterable[str]) -> str:
    canonical = "\n".join(sorted(sample_ids)).encode("utf-8")
    return "dup-" + hashlib.sha256(canonical).hexdigest()[:16]


def deduplicate_samples(
    samples: Iterable[PreparedSample],
    config: DeduplicationConfig | None = None,
    *,
    near_duplicate_pairs: Iterable[tuple[str, str, float]] | None = None,
) -> DeduplicationResult:
    """Detect duplicates while retaining all samples by default.

    Near-duplicate comparisons default to an exhaustive, dependency-free scan.
    Callers that already computed candidate pairs (for example a scalable
    MinHash pass) can supply them explicitly and skip the pairwise scan.

    The result records groups for leakage-safe splitting even when no sample is
    excluded.
    """

    policy = config or DeduplicationConfig()
    ordered = list(samples)
    ids = [sample.sample_id for sample in ordered]
    if len(set(ids)) != len(ids):
        raise ValueError("Deduplication requires unique sample IDs")
    union_find = _UnionFind(ids)
    hash_groups: dict[str, list[str]] = {}
    by_id = {sample.sample_id: sample for sample in ordered}
    for sample in ordered:
        hash_groups.setdefault(sample.content_sha256, []).append(sample.sample_id)
    exact_groups = tuple(
        tuple(group) for group in hash_groups.values() if len(group) > 1
    )
    decisions: list[DuplicateDecision] = []
    for group in exact_groups:
        keeper = group[0]
        for duplicate_id in group[1:]:
            decisions.append(
                DuplicateDecision(
                    duplicate_id,
                    keeper,
                    "exact",
                    1.0,
                    "identical UTF-8 content hash",
                )
            )
            union_find.union(keeper, duplicate_id)

    near_pairs: list[tuple[str, str, float]] = []
    comparison_text = {sample.sample_id: _similarity_text(sample, policy) for sample in ordered}
    if near_duplicate_pairs is None:
        pair_candidates = (
            (first.sample_id, second.sample_id)
            for index, first in enumerate(ordered)
            for second in ordered[index + 1 :]
            if first.content_sha256 != second.content_sha256
        )
        for first_id, second_id in pair_candidates:
            similarity = SequenceMatcher(
                None,
                comparison_text[first_id],
                comparison_text[second_id],
                autojunk=False,
            ).ratio()
            if similarity >= policy.near_duplicate_threshold:
                near_pairs.append((first_id, second_id, similarity))
                union_find.union(first_id, second_id)
                decisions.append(
                    DuplicateDecision(
                        second_id,
                        first_id,
                        "near",
                        similarity,
                        "similarity threshold reached; whitespace policy preserved separately",
                    )
                )
    else:
        for first_id, second_id, similarity in near_duplicate_pairs:
            if first_id not in by_id or second_id not in by_id:
                continue
            if similarity < policy.near_duplicate_threshold:
                continue
            if by_id[first_id].content_sha256 == by_id[second_id].content_sha256:
                continue
            near_pairs.append((first_id, second_id, float(similarity)))
            union_find.union(first_id, second_id)
            decisions.append(
                DuplicateDecision(
                    second_id,
                    first_id,
                    "near",
                    float(similarity),
                    "precomputed candidate pair met the similarity threshold",
                )
            )

    grouped_ids: dict[str, list[str]] = {}
    for sample_id in ids:
        grouped_ids.setdefault(union_find.find(sample_id), []).append(sample_id)
    sample_to_group: dict[str, str] = {}
    for group in grouped_ids.values():
        stable_group = _group_id(group)
        for sample_id in group:
            sample_to_group[sample_id] = stable_group

    excluded_ids: set[str] = set()
    if policy.exclude_exact_duplicates or policy.exclude_near_duplicates:
        for group in grouped_ids.values():
            keeper = group[0]
            for duplicate_id in group[1:]:
                exact = by_id[keeper].content_sha256 == by_id[duplicate_id].content_sha256
                if (exact and policy.exclude_exact_duplicates) or (
                    not exact and policy.exclude_near_duplicates
                ):
                    excluded_ids.add(duplicate_id)
    retained = tuple(sample for sample in ordered if sample.sample_id not in excluded_ids)
    excluded = tuple(sample for sample in ordered if sample.sample_id in excluded_ids)
    return DeduplicationResult(
        retained,
        excluded,
        sample_to_group,
        exact_groups,
        tuple(near_pairs),
        tuple(decisions),
    )
