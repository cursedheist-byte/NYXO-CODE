"""Reproducible duplicate-aware train/validation/test splitting."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .deduplication import DeduplicationResult, deduplicate_samples
from .preprocessing import PreparedSample

SPLIT_ORDER = ("train", "validation", "test")
_SPLIT_NAMES = frozenset(SPLIT_ORDER)


class SplitError(ValueError):
    """Raised when a split cannot satisfy its leakage constraints."""


@dataclass(frozen=True)
class SplitConfig:
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 1337
    prevent_duplicate_leakage: bool = True
    prevent_source_leakage: bool = False
    require_source_isolation: bool = False

    def __post_init__(self) -> None:
        ratios = (self.train_ratio, self.validation_ratio, self.test_ratio)
        if any(ratio < 0.0 for ratio in ratios):
            raise ValueError("split ratios must be non-negative")
        if abs(sum(ratios) - 1.0) > 1e-8:
            raise ValueError("split ratios must sum to 1")
        if self.train_ratio == 0.0:
            raise ValueError("train_ratio must be positive")
        if self.validation_ratio == 0.0 and self.test_ratio == 0.0:
            raise ValueError("at least one non-training split must have a positive ratio")
        if self.require_source_isolation and not self.prevent_source_leakage:
            raise ValueError("require_source_isolation requires prevent_source_leakage")

    def ratios(self) -> dict[str, float]:
        return {
            "train": self.train_ratio,
            "validation": self.validation_ratio,
            "test": self.test_ratio,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def expected_split_counts(total: int, config: SplitConfig) -> dict[str, int]:
    """Largest-remainder integer quotas; the counts always sum to ``total``."""

    if total < 0:
        raise ValueError("total cannot be negative")
    ratios = config.ratios()
    quotas = {name: total * ratios[name] for name in SPLIT_ORDER}
    counts = {name: int(math.floor(quota)) for name, quota in quotas.items()}
    remainder = total - sum(counts.values())
    ranked = sorted(
        SPLIT_ORDER,
        key=lambda name: (-(quotas[name] - counts[name]), SPLIT_ORDER.index(name)),
    )
    for index in range(remainder):
        counts[ranked[index % len(ranked)]] += 1
    return counts


@dataclass(frozen=True)
class SplitAssignment:
    split_schema_version: int
    split_id: str
    manifest_id: str
    dataset_version: str
    config: SplitConfig
    sample_to_split: dict[str, str]
    group_to_split: dict[str, str]
    counts: dict[str, int]
    created_at: str
    provenance: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "split_schema_version": self.split_schema_version,
            "split_id": self.split_id,
            "manifest_id": self.manifest_id,
            "dataset_version": self.dataset_version,
            "config": self.config.to_dict(),
            "sample_to_split": self.sample_to_split,
            "group_to_split": self.group_to_split,
            "counts": self.counts,
            "created_at": self.created_at,
            "provenance": self.provenance,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "SplitAssignment":
        return cls(
            split_schema_version=int(values.get("split_schema_version", 0)),
            split_id=str(values.get("split_id", "")),
            manifest_id=str(values.get("manifest_id", "")),
            dataset_version=str(values.get("dataset_version", "")),
            config=SplitConfig(**values["config"]),
            sample_to_split=dict(values.get("sample_to_split", {})),
            group_to_split=dict(values.get("group_to_split", {})),
            counts={key: int(value) for key, value in values.get("counts", {}).items()},
            created_at=str(values.get("created_at", "")),
            provenance=dict(values.get("provenance", {})),
            notes=tuple(str(note) for note in values.get("notes", [])),
        )

    def validate(self) -> None:
        if self.split_schema_version != 1:
            raise SplitError(f"Unsupported split schema version: {self.split_schema_version}")
        if not self.split_id or not self.manifest_id or not self.dataset_version:
            raise SplitError("Split assignment is missing identity metadata")
        if set(self.sample_to_split.values()) - _SPLIT_NAMES:
            raise SplitError("Split assignment contains an unknown split name")
        if set(self.counts) - _SPLIT_NAMES:
            raise SplitError("Split counts contain an unknown split name")
        if sum(self.counts.values()) != len(self.sample_to_split):
            raise SplitError("Split counts do not match sample assignments")
        observed = Counter(self.sample_to_split.values())
        for name in SPLIT_ORDER:
            if int(self.counts.get(name, 0)) != observed.get(name, 0):
                raise SplitError(f"Split count for {name!r} does not match its assignments")
        if set(self.group_to_split.values()) - _SPLIT_NAMES:
            raise SplitError("Group assignment contains an unknown split name")

    def save_immutable(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        if destination.exists():
            existing = SplitAssignment.from_dict(json.loads(destination.read_text(encoding="utf-8")))
            if existing.sample_to_split != self.sample_to_split or existing.split_id != self.split_id:
                raise FileExistsError(f"Refusing to replace immutable split record: {destination}")
            return destination
        destination.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "SplitAssignment":
        assignment = cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        assignment.validate()
        return assignment


def _assignment_id(
    sample_to_split: dict[str, str],
    group_to_split: dict[str, str],
    config: SplitConfig,
    provenance: dict[str, Any],
    notes: tuple[str, ...],
) -> str:
    payload = {
        "sample_to_split": sample_to_split,
        "group_to_split": group_to_split,
        "config": config.to_dict(),
        "provenance": provenance,
        "notes": list(notes),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]


@dataclass(frozen=True)
class _Unit:
    key: str
    member_ids: tuple[str, ...]
    size: int
    category: str
    sources: frozenset[str]


def _dominant_category(samples: list[PreparedSample]) -> str:
    counts = Counter(
        str(sample.metadata.get("task_category") or "unclassified") for sample in samples
    )
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _duplicate_units(
    samples: list[PreparedSample],
    deduplication: DeduplicationResult,
) -> list[_Unit]:
    members: dict[str, list[PreparedSample]] = {}
    for sample in samples:
        members.setdefault(deduplication.group_for(sample.sample_id), []).append(sample)
    units: list[_Unit] = []
    for group_id, group_samples in members.items():
        units.append(
            _Unit(
                key=f"group:{group_id}",
                member_ids=tuple(sample.sample_id for sample in group_samples),
                size=len(group_samples),
                category=_dominant_category(group_samples),
                sources=frozenset(sample.source_id for sample in group_samples),
            )
        )
    return units


def _source_units(
    samples: list[PreparedSample],
    deduplication: DeduplicationResult,
) -> list[_Unit]:
    """Group whole sources, merging sources that share a duplicate group."""

    parent: dict[str, str] = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(first: str, second: str) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parent[max(first_root, second_root)] = min(first_root, second_root)

    for sample in samples:
        find(sample.source_id)
    grouped_by_dup: dict[str, set[str]] = {}
    for sample in samples:
        grouped_by_dup.setdefault(deduplication.group_for(sample.sample_id), set()).add(
            sample.source_id
        )
    for sources in grouped_by_dup.values():
        ordered = sorted(sources)
        for other in ordered[1:]:
            union(ordered[0], other)

    clusters: dict[str, list[PreparedSample]] = {}
    for sample in samples:
        clusters.setdefault(find(sample.source_id), []).append(sample)
    units: list[_Unit] = []
    for root, cluster_samples in clusters.items():
        units.append(
            _Unit(
                key=f"source-cluster:{root}",
                member_ids=tuple(sample.sample_id for sample in cluster_samples),
                size=len(cluster_samples),
                category=_dominant_category(cluster_samples),
                sources=frozenset(sample.source_id for sample in cluster_samples),
            )
        )
    return units


def _shuffled_units(units: list[_Unit], seed: int) -> list[_Unit]:
    ordered = list(units)
    random.Random(seed).shuffle(ordered)
    position = {unit.key: index for index, unit in enumerate(ordered)}
    ordered.sort(key=lambda unit: (-unit.size, position[unit.key]))
    return ordered


def _goals(sizes: list[int], targets: dict[str, int]) -> list[int] | None:
    """Return split indices that exactly partition ``sizes``, or ``None``."""

    if sum(sizes) != sum(targets.values()):
        return None
    if any(size > max(targets.values()) for size in sizes):
        return None
    for target in targets.values():
        if target < 0:
            return None
    order = list(SPLIT_ORDER)
    item_order = sorted(range(len(sizes)), key=lambda index: (-sizes[index], index))
    remaining = {name: targets[name] for name in order}
    assignment: dict[int, int] = {}
    seen: set[tuple[int, tuple[int, ...]]] = set()
    nodes = [0]

    def search(position: int) -> bool:
        nodes[0] += 1
        if nodes[0] > 200_000:
            raise SplitError("source partition search exceeded its safety limit")
        if position == len(item_order):
            return all(value == 0 for value in remaining.values())
        state = (position, tuple(remaining[name] for name in order))
        if state in seen:
            return False
        index = item_order[position]
        size = sizes[index]
        for split_index in sorted(
            range(len(order)),
            key=lambda idx: (-remaining[order[idx]], idx),
        ):
            name = order[split_index]
            if remaining[name] < size:
                continue
            remaining[name] -= size
            assignment[index] = split_index
            if search(position + 1):
                return True
            remaining[name] += size
            assignment.pop(index, None)
        seen.add(state)
        return False

    try:
        found = search(0)
    except SplitError:
        return None
    if not found:
        return None
    return [assignment[index] for index in range(len(sizes))]


def _assign_exact_units(
    units: list[_Unit],
    targets: dict[str, int],
    ratios: dict[str, float],
) -> dict[str, str] | None:
    """Quota-fill atomic units so singleton units hit the targets exactly.

    Category pressure is the primary score so every category is spread across
    the splits in roughly the configured proportions. Global quotas are only
    ever reduced, never overshot, while a unit can still fit; with singleton
    units that guarantees the largest-remainder counts exactly.
    """

    category_totals: Counter[str] = Counter()
    for unit in units:
        category_totals[unit.category] += unit.size
    remaining = dict(targets)
    current = {name: 0 for name in SPLIT_ORDER}
    category_current: dict[str, dict[str, int]] = {
        category: {name: 0 for name in SPLIT_ORDER} for category in category_totals
    }
    category_targets = {
        category: {
            name: max(category_totals[category] * ratios[name], 1e-12)
            for name in SPLIT_ORDER
        }
        for category in category_totals
    }
    unit_split: dict[str, str] = {}
    for unit in units:
        eligible = [
            name
            for name in SPLIT_ORDER
            if remaining[name] >= unit.size and remaining[name] > 0
        ]
        if not eligible:
            return None
        selected = min(
            eligible,
            key=lambda name: (
                category_current[unit.category][name] / category_targets[unit.category][name],
                current[name] / max(targets[name], 1),
                SPLIT_ORDER.index(name),
            ),
        )
        unit_split[unit.key] = selected
        current[selected] += unit.size
        remaining[selected] -= unit.size
        category_current[unit.category][selected] += unit.size
    if any(value != 0 for value in remaining.values()):
        return None
    return unit_split


def _assign_source_units(
    units: list[_Unit],
    ratios: dict[str, float],
) -> dict[str, str]:
    """Assign whole sources to splits with the closest achievable proportions.

    Exact record quotas are generally unreachable when each repository must stay
    in one split, so this mode deliberately trades exact counts for isolation.
    """

    active = [name for name in SPLIT_ORDER if ratios[name] > 0.0]
    if len(units) < len(active):
        raise SplitError(
            "Strict source isolation needs at least one whole source for every "
            f"non-empty split; received {len(units)} source(s) for {len(active)} split(s)"
        )
    unit_split: dict[str, str] = {}
    current = {name: 0 for name in SPLIT_ORDER}
    total = sum(unit.size for unit in units)

    def score(name: str, size: int) -> float:
        projected = current[name] + size
        return projected / max(total * ratios[name], 1e-12)

    for unit in units:
        eligible = [name for name in active if ratios[name] > 0.0]
        selected = min(eligible, key=lambda name: (score(name, unit.size), SPLIT_ORDER.index(name)))
        unit_split[unit.key] = selected
        current[selected] += unit.size

    # Guarantee that every requested non-training split receives at least one
    # whole source when a donor split can spare one.
    for name in active:
        if current[name] > 0:
            continue
        donors = [split for split in active if current[split] > 0]
        movable = [
            unit
            for unit in units
            if unit_split[unit.key] in donors and sum(
                1 for candidate in units if unit_split[candidate.key] == unit_split[unit.key]
            )
            > 1
        ]
        if not movable:
            continue
        chosen = min(
            movable,
            key=lambda unit: (
                abs((current[name] + unit.size) / max(total * ratios[name], 1e-12) - 1.0),
                unit.size,
                unit.key,
            ),
        )
        donor = unit_split[chosen.key]
        current[donor] -= chosen.size
        current[name] += chosen.size
        unit_split[chosen.key] = name

    return unit_split


def _provenance(
    samples: list[PreparedSample],
    sample_to_split: dict[str, str],
    *,
    mode: str,
    source_leakage_requested: bool,
    source_leakage_applied: bool,
    targets: dict[str, int],
    duplicate_groups: int,
) -> dict[str, Any]:
    sources: dict[str, dict[str, int]] = {}
    categories: dict[str, dict[str, int]] = {}
    for sample in samples:
        split = sample_to_split[sample.sample_id]
        source = sources.setdefault(sample.source_id, {name: 0 for name in SPLIT_ORDER})
        source[split] += 1
        category_name = str(sample.metadata.get("task_category") or "unclassified")
        category = categories.setdefault(category_name, {name: 0 for name in SPLIT_ORDER})
        category[split] += 1
    return {
        "mode": mode,
        "source_leakage_requested": source_leakage_requested,
        "source_leakage_applied": source_leakage_applied,
        "targets": dict(targets),
        "duplicate_groups": duplicate_groups,
        "sources": sources,
        "categories": categories,
    }


def split_samples(
    samples: Iterable[PreparedSample],
    *,
    manifest_id: str,
    dataset_version: str,
    config: SplitConfig | None = None,
    deduplication: DeduplicationResult | None = None,
) -> SplitAssignment:
    policy = config or SplitConfig()
    ordered = list(samples)
    if not ordered:
        raise SplitError("Cannot split an empty sample collection")
    if len({sample.sample_id for sample in ordered}) != len(ordered):
        raise SplitError("Cannot split a sample collection with duplicate sample IDs")
    dedup_result = deduplication or deduplicate_samples(ordered)
    sample_ids = {sample.sample_id for sample in ordered}
    if set(dedup_result.sample_to_group) != sample_ids:
        raise SplitError("Deduplication result does not cover every sample")

    targets = expected_split_counts(len(ordered), policy)
    notes: list[str] = []
    mode = "dedup_group"
    unit_to_split: dict[str, str] | None = None
    units: list[_Unit] = []

    if policy.prevent_source_leakage:
        source_units = _shuffled_units(_source_units(ordered, dedup_result), policy.seed)
        split_indices = _goals([unit.size for unit in source_units], targets)
        if split_indices is not None:
            unit_to_split = {
                unit.key: SPLIT_ORDER[index]
                for unit, index in zip(source_units, split_indices)
            }
            units = source_units
            mode = "source"
        elif policy.require_source_isolation:
            unit_to_split = _assign_source_units(source_units, policy.ratios())
            units = source_units
            mode = "source_isolated"
            notes.append(
                "Repository-level isolation is mandatory: every source was assigned to "
                "exactly one split. Exact record quotas are not guaranteed under this "
                "constraint; counts are the closest achievable whole-repository partition."
            )
        else:
            notes.append(
                "Source-level leakage prevention was requested but whole sources cannot be "
                "partitioned into the exact split quotas; fell back to duplicate-group "
                "splitting so the configured ratios are preserved."
            )

    if unit_to_split is None:
        units = _shuffled_units(_duplicate_units(ordered, dedup_result), policy.seed)
        unit_to_split = _assign_exact_units(units, targets, policy.ratios())
        if unit_to_split is None:
            # Multi-sample duplicate groups can make the exact quotas unreachable.
            # Keep groups atomic and fall back to best-effort quota filling.
            notes.append(
                "Exact split quotas could not be met without splitting duplicate groups; "
                "counts are within one duplicate-group size of the targets."
            )
            remaining = dict(targets)
            current = {name: 0 for name in SPLIT_ORDER}
            unit_to_split = {}
            for unit in units:
                eligible = [name for name in SPLIT_ORDER if remaining[name] > 0]
                if not eligible:
                    eligible = list(SPLIT_ORDER)
                selected = min(
                    eligible,
                    key=lambda name: (
                        current[name] / max(targets[name], 1),
                        SPLIT_ORDER.index(name),
                    ),
                )
                unit_to_split[unit.key] = selected
                current[selected] += unit.size
                remaining[selected] -= unit.size

    sample_to_split: dict[str, str] = {}
    group_to_split: dict[str, str] = {}
    for unit in units:
        split_name = unit_to_split[unit.key]
        for sample_id in unit.member_ids:
            if sample_id in sample_to_split:
                raise SplitError(f"Sample {sample_id!r} was assigned to more than one split")
            sample_to_split[sample_id] = split_name
        for sample_id in unit.member_ids:
            group_to_split[dedup_result.group_for(sample_id)] = split_name

    if set(sample_to_split) != sample_ids:
        raise SplitError("Split assignment does not cover every sample exactly once")

    counts = {name: sum(value == name for value in sample_to_split.values()) for name in SPLIT_ORDER}
    if counts != targets:
        if mode == "source_isolated":
            notes.append(
                f"Actual split counts {counts} differ from largest-remainder targets {targets} "
                "because whole repositories are atomic. Isolation takes precedence over exact quotas."
            )
        else:
            notes.append(
                f"Actual split counts {counts} differ from largest-remainder targets {targets} "
                "because duplicate groups are atomic."
            )
    if mode == "dedup_group" and not policy.prevent_source_leakage:
        notes.append("Source-level leakage prevention is disabled; provenance is recorded.")
    duplicate_groups = len({dedup_result.group_for(sample.sample_id) for sample in ordered})
    provenance = _provenance(
        ordered,
        sample_to_split,
        mode=mode,
        source_leakage_requested=policy.prevent_source_leakage,
        source_leakage_applied=mode in {"source", "source_isolated"},
        targets=targets,
        duplicate_groups=duplicate_groups,
    )
    provenance["source_isolation_required"] = policy.require_source_isolation
    provenance["actual_ratios"] = {
        name: round(counts[name] / max(len(ordered), 1), 6) for name in SPLIT_ORDER
    }
    assignment = SplitAssignment(
        split_schema_version=1,
        split_id=_assignment_id(sample_to_split, group_to_split, policy, provenance, tuple(notes)),
        manifest_id=manifest_id,
        dataset_version=dataset_version,
        config=policy,
        sample_to_split=sample_to_split,
        group_to_split=group_to_split,
        counts=counts,
        created_at=datetime.now(timezone.utc).isoformat(),
        provenance=provenance,
        notes=tuple(notes),
    )
    assignment.validate()
    return assignment
