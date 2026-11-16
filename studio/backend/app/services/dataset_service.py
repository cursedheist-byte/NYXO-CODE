"""Dataset construction on top of NYXO-CODE Phase 4 components."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import uuid
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from sqlalchemy import func

from src.training.data import (
    DatasetManifest,
    DeduplicationConfig,
    DeduplicationResult,
    LicenseRecord,
    PreprocessingConfig,
    SourceRecord,
    SplitConfig,
    deduplicate_samples,
    expected_split_counts,
    iter_prepared_samples,
    preprocess_jsonl,
    split_samples,
)
from src.training.data.manifest import file_sha256
from src.tokenizer import NyxoTokenizer

from ..config import get_settings
from ..db import SessionLocal
from ..models import Approval, Dataset, Repository, RepositoryFile, utcnow
from .events import log_event
from .jobs import JobCancelled, JobContext
from .security import dataset_directory, UnsafeSourceError
from .similarity import band_hashes, minhash_signature, similarity_of_texts

PREPROCESSING_VERSION = "studio-preprocess-0.1"
DATASET_CATEGORIES = (
    "code_pretraining",
    "documentation",
    "testing_debugging",
    "software_engineering",
    "instruction_training",
)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _atomic_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return count


def slugify(value: str) -> str:
    cleaned = "".join(character.lower() if character.isalnum() else "-" for character in value)
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-")[:60] or "dataset"


def _fixture_hashes(fixtures_dir: Path) -> set[str]:
    hashes: set[str] = set()
    if not fixtures_dir.is_dir():
        return hashes
    for path in sorted(fixtures_dir.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = f"{record.get('prompt', '')}\n{record.get('completion', record.get('expected', ''))}".strip()
                if text:
                    hashes.add(hashlib.sha256(text.encode("utf-8")).hexdigest())
    return hashes


def _eligible_repositories(repository_ids: list[str]) -> list[dict[str, Any]]:
    settings = get_settings()
    with SessionLocal() as session:
        rows = (
            session.query(Repository)
            .filter(Repository.id.in_(repository_ids))
            .order_by(Repository.created_at)
            .all()
        )
        by_id = {row.id: row for row in rows}
        missing = [repo_id for repo_id in repository_ids if repo_id not in by_id]
        if missing:
            raise ValueError(f"Unknown repository IDs: {', '.join(missing)}")
        ordered = [by_id[repo_id] for repo_id in repository_ids]
        results: list[dict[str, Any]] = []
        for repository in ordered:
            if repository.excluded:
                raise ValueError(f"Repository {repository.name} is excluded from dataset builds")
            if repository.status != "completed":
                raise ValueError(
                    f"Repository {repository.name} is not approved/completed (status {repository.status})"
                )
            if repository.license_status != "approved":
                raise ValueError(f"Repository {repository.name} has not passed licence review")
            if not repository.sample_path or not Path(repository.sample_path).is_file():
                raise ValueError(f"Repository {repository.name} has no processed samples")
            try:
                Path(repository.sample_path).resolve().relative_to(settings.workspace_dir)
            except ValueError as exc:
                raise ValueError(
                    f"Repository {repository.name} samples are outside the studio workspace"
                ) from exc
            results.append(
                {
                    "id": repository.id,
                    "name": repository.name,
                    "url": repository.url,
                    "commit_hash": repository.commit_hash,
                    "sample_path": Path(repository.sample_path),
                    "license_spdx": repository.license_spdx,
                    "license_name": repository.license_name,
                    "license_source": repository.license_source,
                    "license_path": repository.license_path,
                    "license_auto": repository.license_auto,
                    "processed_at": repository.processed_at or repository.created_at,
                    "languages": list((repository.languages or {}).keys()),
                    "samples": repository.samples,
                }
            )
    return results


def create_dataset_record(
    *,
    name: str,
    repository_ids: list[str],
    languages: list[str],
    categories: list[str],
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    seed: int,
    near_duplicate_threshold: float,
    exclude_exact_duplicates: bool,
    exclude_near_duplicates: bool,
    max_sample_tokens: int,
    owner_approval_reference: str,
    notes: str | None,
    prevent_source_leakage: bool | None = None,
    require_source_isolation: bool | None = None,
) -> Dataset:
    if not owner_approval_reference.strip():
        raise ValueError("An owner approval reference is required before building a dataset")
    _eligible_repositories(repository_ids)
    if not repository_ids:
        raise ValueError("Select at least one approved repository")
    if not categories:
        categories = list(DATASET_CATEGORIES)
    unknown = set(categories) - set(DATASET_CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown dataset categories: {', '.join(sorted(unknown))}")
    config = {
        "name": name,
        "repository_ids": repository_ids,
        "languages": languages,
        "categories": categories,
        "split": {
            "train_ratio": train_ratio,
            "validation_ratio": validation_ratio,
            "test_ratio": test_ratio,
            "seed": seed,
            "prevent_duplicate_leakage": True,
            "prevent_source_leakage": (
                len(repository_ids) >= 3
                if prevent_source_leakage is None
                else bool(prevent_source_leakage)
            ),
            "require_source_isolation": bool(require_source_isolation)
            if require_source_isolation is not None
            else False,
        },
        "deduplication": {
            "near_duplicate_threshold": near_duplicate_threshold,
            "exclude_exact_duplicates": exclude_exact_duplicates,
            "exclude_near_duplicates": exclude_near_duplicates,
        },
        "max_sample_tokens": max_sample_tokens,
        "preprocessing_version": PREPROCESSING_VERSION,
        "tokenizer_artifact": get_settings().training.default_tokenizer_artifact,
        "notes": notes or "",
    }
    with SessionLocal() as session:
        highest = (
            session.query(func.max(Dataset.version))
            .filter(Dataset.name == name)
            .scalar()
            or 0
        )
        version = int(highest) + 1
        label = f"{slugify(name)}-v{version}"
        record = Dataset(
            id=uuid.uuid4().hex,
            name=name,
            version=version,
            label=label,
            status="queued",
            source_repository_ids=repository_ids,
            config=config,
            license_manifest={},
            statistics={},
            owner_approval_reference=owner_approval_reference.strip(),
        )
        session.add(record)
        session.commit()
        dataset_id = record.id
    log_event(
        "Dataset build queued",
        source="datasets",
        details={"dataset_id": dataset_id, "label": label, "repositories": repository_ids},
    )
    return get_dataset(dataset_id)


def get_dataset(dataset_id: str) -> Dataset:
    with SessionLocal() as session:
        record = session.get(Dataset, dataset_id)
        if record is None:
            raise KeyError(f"Unknown dataset: {dataset_id}")
        session.expunge(record)
        return record


def _fail_dataset(dataset_id: str, message: str) -> None:
    with SessionLocal() as session:
        record = session.get(Dataset, dataset_id)
        if record is not None:
            record.status = "failed"
            record.error = message[:4000]
            record.updated_at = utcnow()
            session.commit()
    log_event(
        "Dataset build failed",
        source="datasets",
        level="error",
        details={"dataset_id": dataset_id, "error": message[:2000]},
    )


def _cross_source_near_pairs(samples, threshold: float) -> list[tuple[str, str, float]]:
    buckets: dict[str, list[str]] = defaultdict(list)
    bands_by_sample: dict[str, list[str]] = {}
    for sample in samples:
        bands = sample.metadata.get("minhash_bands")
        if not isinstance(bands, list) or not bands:
            bands = band_hashes(minhash_signature(sample.text))
        bands_by_sample[sample.sample_id] = bands
        for band in bands:
            buckets[band].append(sample.sample_id)
    candidates: set[tuple[str, str]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        for index, first in enumerate(members):
            for second in members[index + 1 :]:
                pair = (first, second) if first < second else (second, first)
                candidates.add(pair)
                if len(candidates) >= 200_000:
                    break
            if len(candidates) >= 200_000:
                break
        if len(candidates) >= 200_000:
            break
    by_id = {sample.sample_id: sample for sample in samples}
    pairs: list[tuple[str, str, float]] = []
    connections: Counter[str] = Counter()
    for first, second in sorted(candidates):
        if connections[first] >= 5 or connections[second] >= 5:
            continue
        if by_id[first].content_sha256 == by_id[second].content_sha256:
            continue
        similarity = similarity_of_texts(by_id[first].text, by_id[second].text)
        if similarity >= threshold:
            pairs.append((first, second, round(similarity, 4)))
            connections[first] += 1
            connections[second] += 1
    return pairs


def _license_records(repositories: list[dict[str, Any]]) -> tuple[list[LicenseRecord], dict[str, str]]:
    records: list[LicenseRecord] = []
    mapping: dict[str, str] = {}
    by_key: dict[str, str] = {}
    for repository in repositories:
        key = f"{repository['license_spdx'] or repository['license_name']}"
        record_id = by_key.get(key)
        if record_id is None:
            record_id = "lic_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
            by_key[key] = record_id
            permissive = bool(repository["license_auto"])
            records.append(
                LicenseRecord(
                    record_id=record_id,
                    name=repository["license_name"] or "Unknown",
                    version=repository["license_spdx"] or "detected",
                    locator=repository["license_path"] or repository["url"],
                    rights_status="permissive" if permissive else "owner-reviewed",
                    commercial_training_permitted=True if permissive else None,
                    modification_permitted=True if permissive else None,
                    redistribution_permitted=True if permissive else None,
                    restrictions=() if permissive else ("copyleft-or-conditional-license",),
                    review_status="approved",
                )
            )
        mapping[repository["id"]] = record_id
    return records, mapping


def run_dataset_build(context: JobContext, dataset_id: str) -> dict[str, Any]:
    settings = get_settings()
    dataset = get_dataset(dataset_id)
    config = dict(dataset.config)
    repositories = _eligible_repositories(list(config["repository_ids"]))
    directory = dataset_directory(settings, dataset_id)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sources_dir = directory / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    try:
        with SessionLocal() as session:
            record = session.get(Dataset, dataset_id)
            if record is not None:
                record.status = "building"
                record.updated_at = utcnow()
                session.commit()

        language_filter = set(config.get("languages") or [])
        category_filter = set(config.get("categories") or DATASET_CATEGORIES)
        context_limit = int(config.get("max_sample_tokens", 256))
        tokenizer = NyxoTokenizer.from_pretrained(
            settings.resolve(config["tokenizer_artifact"])
        )
        fixture_hashes = _fixture_hashes(settings.resolve(settings.evaluation.fixtures_dir))
        rejection_entries: list[dict[str, Any]] = []
        source_counts: dict[str, int] = {}
        source_languages: dict[str, set[str]] = defaultdict(set)
        filtered_sources: list[dict[str, Any]] = []
        total_candidates = 0

        for repo_index, repository in enumerate(repositories):
            context.check_cancelled()
            context.progress(
                5.0 + repo_index / max(len(repositories), 1) * 15.0,
                f"Filtering {repository['name']}",
            )
            filtered_path = sources_dir / f"{repository['id']}.jsonl"
            included = 0
            with repository["sample_path"].open("r", encoding="utf-8") as source, filtered_path.open(
                "w", encoding="utf-8", newline="\n"
            ) as destination:
                for line_number, line in enumerate(source, start=1):
                    if not line.strip():
                        continue
                    context.check_cancelled()
                    record = json.loads(line)
                    metadata = dict(record.get("metadata") or {})
                    language = str(metadata.get("programming_language", "unknown"))
                    category = str(metadata.get("task_category", metadata.get("category", "unclassified")))
                    sample_id = str(record.get("id", f"{repository['id']}:line:{line_number}"))
                    if language_filter and language not in language_filter:
                        rejection_entries.append(
                            {
                                "sample_id": sample_id,
                                "repository_id": repository["id"],
                                "path": metadata.get("path"),
                                "reason": "language_filtered",
                                "detail": language,
                            }
                        )
                        continue
                    if category not in category_filter:
                        rejection_entries.append(
                            {
                                "sample_id": sample_id,
                                "repository_id": repository["id"],
                                "path": metadata.get("path"),
                                "reason": "category_filtered",
                                "detail": category,
                            }
                        )
                        continue
                    text = record.get("text")
                    if not isinstance(text, str) or not text.strip():
                        rejection_entries.append(
                            {
                                "sample_id": sample_id,
                                "repository_id": repository["id"],
                                "path": metadata.get("path"),
                                "reason": "empty_sample",
                            }
                        )
                        continue
                    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    if content_hash in fixture_hashes:
                        rejection_entries.append(
                            {
                                "sample_id": sample_id,
                                "repository_id": repository["id"],
                                "path": metadata.get("path"),
                                "reason": "evaluation_contamination",
                            }
                        )
                        continue
                    token_count = len(tokenizer.encode(text, add_special_tokens=True))
                    if token_count > context_limit:
                        rejection_entries.append(
                            {
                                "sample_id": sample_id,
                                "repository_id": repository["id"],
                                "path": metadata.get("path"),
                                "reason": "exceeds_context",
                                "detail": f"{token_count} > {context_limit}",
                            }
                        )
                        continue
                    if total_candidates >= settings.limits.max_total_samples:
                        rejection_entries.append(
                            {
                                "sample_id": sample_id,
                                "repository_id": repository["id"],
                                "path": metadata.get("path"),
                                "reason": "sample_limit",
                            }
                        )
                        continue
                    metadata["token_count"] = token_count
                    metadata["dataset_filter_version"] = PREPROCESSING_VERSION
                    record["metadata"] = metadata
                    destination.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                    included += 1
                    total_candidates += 1
                    source_languages[repository["id"]].add(language)
            source_counts[repository["id"]] = included
            if included > 0:
                filtered_sources.append({**repository, "filtered_path": filtered_path, "included": included})

        context.check_cancelled()
        if not filtered_sources:
            raise ValueError("No samples passed language, category, and context filters")

        context.progress(22.0, "Building provenance manifest")
        licenses, license_map = _license_records(filtered_sources)
        source_records: list[SourceRecord] = []
        for repository in filtered_sources:
            source_records.append(
                SourceRecord(
                    source_id=repository["id"],
                    source_name=repository["name"],
                    source_locator=str(repository["filtered_path"].relative_to(settings.workspace_dir)).replace("\\", "/"),
                    snapshot_or_version=repository["commit_hash"] or "unknown",
                    acquisition_timestamp=repository["processed_at"],
                    license_record_id=license_map[repository["id"]],
                    content_hash=file_sha256(repository["filtered_path"]),
                    file_or_sample_count=repository["included"],
                    language_or_modality=tuple(sorted(source_languages[repository["id"]])) or ("code",),
                    preprocessing_version=PREPROCESSING_VERSION,
                    privacy_review_status="approved",
                    inclusion_or_exclusion_reason=(
                        "Owner-approved repository included after licence review and content filtering"
                    ),
                    owner_approval_reference=dataset.owner_approval_reference or "owner-approval",
                    status="approved",
                )
            )
        manifest = DatasetManifest(
            schema_version=1,
            manifest_id=uuid.uuid4().hex,
            dataset_version=dataset.label,
            created_at=datetime.now(timezone.utc).isoformat(),
            purpose=f"NYXO-CODE coding dataset {dataset.label} built by Repository Training Studio",
            preprocessing_version=PREPROCESSING_VERSION,
            owner_approval_reference=dataset.owner_approval_reference or "owner-approval",
            approved_for_training=True,
            license_records=tuple(licenses),
            sources=tuple(source_records),
        )
        manifest.validate(require_approved=True)
        manifest.verify_sources(settings.workspace_dir)
        manifest_path = directory / "manifest.json"
        manifest.save(manifest_path)
        _atomic_json(
            directory / "license_manifest.json",
            {
                "dataset": dataset.label,
                "records": [license_record.to_dict() for license_record in licenses],
                "sources": [source_record.to_dict() for source_record in source_records],
            },
        )

        def combined_records():
            for repository in filtered_sources:
                with repository["filtered_path"].open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            yield json.loads(line)

        combined_path = directory / "raw" / "combined.jsonl"
        _atomic_jsonl(combined_path, combined_records())

        context.progress(30.0, "Validating and preprocessing samples with NYXO Phase 4")
        processed_all = directory / "processed_all.jsonl"
        report = preprocess_jsonl(
            combined_path,
            processed_all,
            manifest,
            PreprocessingConfig(version=PREPROCESSING_VERSION),
            project_root=settings.workspace_dir,
            strict=False,
        )
        _atomic_json( directory / "preprocessing_report.json", report.to_dict())
        if report.records_accepted == 0:
            raise ValueError("NYXO preprocessing accepted no samples")

        context.progress(40.0, "Detecting exact and near duplicates")
        samples = tuple(iter_prepared_samples(processed_all))
        if len(samples) > settings.limits.max_total_samples:
            raise ValueError("Processed sample count exceeds the configured total limit")
        near_pairs = _cross_source_near_pairs(samples, float(config["deduplication"]["near_duplicate_threshold"]))
        dedup_config = DeduplicationConfig(
            near_duplicate_threshold=float(config["deduplication"]["near_duplicate_threshold"]),
            exclude_exact_duplicates=bool(config["deduplication"]["exclude_exact_duplicates"]),
            exclude_near_duplicates=bool(config["deduplication"]["exclude_near_duplicates"]),
        )
        deduplication = deduplicate_samples(samples, dedup_config, near_duplicate_pairs=near_pairs)
        retained = deduplication.retained_samples
        if not retained:
            raise ValueError("No samples remained after deduplication")
        retained_ids = {sample.sample_id for sample in retained}
        filtered_dedup = DeduplicationResult(
            retained_samples=retained,
            excluded_samples=deduplication.excluded_samples,
            sample_to_group={
                sample_id: group
                for sample_id, group in deduplication.sample_to_group.items()
                if sample_id in retained_ids
            },
            exact_groups=deduplication.exact_groups,
            near_duplicate_pairs=deduplication.near_duplicate_pairs,
            decisions=deduplication.decisions,
        )
        _atomic_json(
            directory / "duplicate_report.json",
            {
                **deduplication.to_dict(),
                "cross_source_candidate_pairs": len(near_pairs),
            },
        )
        processed_path = directory / "deduplicated.jsonl"
        _atomic_jsonl(processed_path, (sample.to_dict() for sample in retained))

        context.check_cancelled()
        context.progress(60.0, "Creating duplicate-aware train/validation/test split")
        split_config = SplitConfig(
            train_ratio=float(config["split"]["train_ratio"]),
            validation_ratio=float(config["split"]["validation_ratio"]),
            test_ratio=float(config["split"]["test_ratio"]),
            seed=int(config["split"]["seed"]),
            prevent_duplicate_leakage=bool(
                config["split"].get("prevent_duplicate_leakage", True)
            ),
            prevent_source_leakage=bool(config["split"].get("prevent_source_leakage", False)),
            require_source_isolation=bool(
                config["split"].get("require_source_isolation", False)
            ),
        )
        expected_counts = expected_split_counts(len(retained), split_config)
        split = split_samples(
            retained,
            manifest_id=manifest.manifest_id,
            dataset_version=manifest.dataset_version,
            config=split_config,
            deduplication=filtered_dedup,
        )
        if set(split.sample_to_split) != retained_ids:
            raise ValueError("Split assignment does not cover every retained sample exactly once")
        for note in split.notes:
            log_event(
                "Dataset split note",
                source="datasets",
                level="warning" if "fell back" in note or "differ" in note else "info",
                details={"dataset_id": dataset_id, "note": note},
            )
        if split.counts != expected_counts:
            log_event(
                "Dataset split counts differ from exact quotas",
                source="datasets",
                level="warning",
                details={
                    "dataset_id": dataset_id,
                    "expected": expected_counts,
                    "actual": split.counts,
                    "mode": split.provenance.get("mode"),
                },
            )
        split_path = directory / "split_assignment.json"
        split.save_immutable(split_path)

        context.progress(75.0, "Computing dataset statistics")
        language_counter: Counter[str] = Counter()
        category_counter: Counter[str] = Counter()
        content_type_counter: Counter[str] = Counter()
        tokens_by_split: dict[str, int] = defaultdict(int)
        token_lengths: list[int] = []
        total_tokens = 0
        source_tokens: Counter[str] = Counter()
        for index, sample in enumerate(retained):
            if index % 200 == 0:
                context.check_cancelled()
            metadata = sample.metadata
            language = str(metadata.get("programming_language", "unknown"))
            category = str(metadata.get("task_category", "unclassified"))
            language_counter[language] += 1
            category_counter[category] += 1
            content_type_counter[str(metadata.get("content_type", "unknown"))] += 1
            token_count = int(metadata.get("token_count") or len(tokenizer.encode(sample.text, add_special_tokens=True)))
            total_tokens += token_count
            source_tokens[sample.source_id] += token_count
            token_lengths.append(token_count)
            split_name = split.sample_to_split[sample.sample_id]
            tokens_by_split[split_name] += token_count
        token_lengths.sort()

        def percentile(values: list[int], ratio: float) -> int:
            if not values:
                return 0
            index = min(len(values) - 1, max(0, math.ceil(len(values) * ratio) - 1))
            return values[index]

        rejection_counter: Counter[str] = Counter(entry["reason"] for entry in rejection_entries)
        for repository in filtered_sources:
            with SessionLocal() as session:
                rows = (
                    session.query(RepositoryFile.reason, func.count(RepositoryFile.id))
                    .filter(
                        RepositoryFile.repository_id == repository["id"],
                        RepositoryFile.decision == "rejected",
                    )
                    .group_by(RepositoryFile.reason)
                    .all()
                )
            for reason, count in rows:
                base = str(reason or "rejected").split(":", 1)[0]
                rejection_counter[f"ingestion:{base}"] += int(count)
        duplicate_stats = {
            "exact_duplicate_groups": len(deduplication.exact_groups),
            "near_duplicate_pairs": len(deduplication.near_duplicate_pairs),
            "excluded_duplicate_samples": len(deduplication.excluded_samples),
            "cross_source_candidate_pairs": len(near_pairs),
        }
        split_audit = {
            "mode": split.provenance.get("mode"),
            "targets": expected_counts,
            "actual": split.counts,
            "exact": split.counts == expected_counts,
            "notes": list(split.notes),
            "source_leakage_requested": split.provenance.get("source_leakage_requested"),
            "source_leakage_applied": split.provenance.get("source_leakage_applied"),
            "duplicate_groups": split.provenance.get("duplicate_groups"),
            "sources": split.provenance.get("sources", {}),
            "categories": split.provenance.get("categories", {}),
        }
        statistics = {
            "records": len(retained),
            "tokens": total_tokens,
            "splits": {
                name: {
                    "records": sum(1 for value in split.sample_to_split.values() if value == name),
                    "tokens": tokens_by_split.get(name, 0),
                }
                for name in ("train", "validation", "test")
            },
            "language_distribution": dict(language_counter),
            "category_distribution": dict(category_counter),
            "content_type_distribution": dict(content_type_counter),
            "token_length": {
                "max": token_lengths[-1] if token_lengths else 0,
                "mean": round(total_tokens / len(retained), 2) if retained else 0,
                "p50": percentile(token_lengths, 0.50),
                "p90": percentile(token_lengths, 0.90),
                "p99": percentile(token_lengths, 0.99),
                "context_limit": context_limit,
            },
            "source_tokens": dict(source_tokens),
            "duplicates": duplicate_stats,
            "split_audit": split_audit,
            "rejections": dict(rejection_counter),
            "license_manifest": [record.to_dict() for record in licenses],
            "source_repositories": [
                {
                    "repository_id": repository["id"],
                    "name": repository["name"],
                    "url": repository["url"],
                    "commit": repository["commit_hash"],
                    "license": repository["license_spdx"] or repository["license_name"],
                    "included_samples": repository["included"],
                }
                for repository in filtered_sources
            ],
            "built_at": datetime.now(timezone.utc).isoformat(),
        }
        rejection_report = {
            "dataset_id": dataset_id,
            "dataset_level_rejections": rejection_entries,
            "counts": dict(rejection_counter),
            "preprocessing_issues": report.to_dict().get("issues", []),
        }
        _atomic_json(directory / "rejection_report.json", rejection_report)
        _atomic_json(directory / "statistics.json", statistics)
        _atomic_json(directory / "dataset.json", {
            "id": dataset_id,
            "name": dataset.name,
            "version": dataset.version,
            "label": dataset.label,
            "config": config,
            "owner_approval_reference": dataset.owner_approval_reference,
            "manifest": manifest.to_dict(),
        })

        content_hash = hashlib.sha256(
            (
                json.dumps(manifest.to_dict(), sort_keys=True)
                + file_sha256(processed_path)
                + json.dumps(split.to_dict(), sort_keys=True)
                + json.dumps([record.to_dict() for record in licenses], sort_keys=True)
            ).encode("utf-8")
        ).hexdigest()

        context.progress(96.0, "Finalizing dataset record")
        with SessionLocal() as session:
            record = session.get(Dataset, dataset_id)
            if record is not None:
                record.status = "ready"
                record.records = len(retained)
                record.tokens = total_tokens
                record.train_count = int(split.counts.get("train", 0))
                record.validation_count = int(split.counts.get("validation", 0))
                record.test_count = int(split.counts.get("test", 0))
                record.max_sample_tokens = statistics["token_length"]["max"]
                record.manifest_path = str(manifest_path)
                record.processed_path = str(processed_path)
                record.split_path = str(split_path)
                record.directory = str(directory)
                record.statistics = statistics
                record.license_manifest = {
                    "records": [license_record.to_dict() for license_record in licenses],
                    "sources": [source_record.to_dict() for source_record in source_records],
                }
                record.content_hash = content_hash
                record.error = None
                record.updated_at = utcnow()
                session.commit()
        log_event(
            "Dataset build completed",
            source="datasets",
            details={
                "dataset_id": dataset_id,
                "label": dataset.label,
                "records": len(retained),
                "tokens": total_tokens,
                "splits": split.counts,
                "content_hash": content_hash,
            },
        )
        context.progress(100.0, "Dataset ready for review")
        return {
            "dataset_id": dataset_id,
            "label": dataset.label,
            "records": len(retained),
            "tokens": total_tokens,
            "splits": split.counts,
        }
    except JobCancelled:
        _fail_dataset(dataset_id, "Build cancelled by owner")
        raise
    except Exception as exc:  # noqa: BLE001 - job boundary
        _fail_dataset(dataset_id, f"{type(exc).__name__}: {exc}")
        raise


def freeze_dataset(dataset_id: str, *, reference: str, note: str | None = None) -> Dataset:
    if not reference.strip():
        raise ValueError("Freezing a dataset requires an owner approval reference")
    with SessionLocal() as session:
        record = session.get(Dataset, dataset_id)
        if record is None:
            raise KeyError(f"Unknown dataset: {dataset_id}")
        if record.status == "frozen":
            session.expunge(record)
            return record
        if record.status != "ready":
            raise ValueError(f"Only ready datasets can be frozen (status {record.status})")
        record.status = "frozen"
        record.frozen_at = utcnow()
        record.updated_at = utcnow()
        session.add(
            Approval(
                kind="dataset_freeze",
                subject_id=dataset_id,
                decision="approved",
                reference=reference.strip(),
                note=note,
            )
        )
        session.commit()
        session.expunge(record)
    with SessionLocal() as session:
        record = session.get(Dataset, dataset_id)
        if record and record.directory:
            dataset_json = Path(record.directory) / "dataset.json"
            if dataset_json.is_file():
                payload = json.loads(dataset_json.read_text(encoding="utf-8"))
                payload["frozen_at"] = record.frozen_at
                payload["freeze_reference"] = reference
                _atomic_json(dataset_json, payload)
    log_event(
        "Dataset frozen by owner",
        source="datasets",
        details={"dataset_id": dataset_id, "reference": reference},
    )
    return get_dataset(dataset_id)


def dataset_records(
    dataset_id: str,
    *,
    split: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    dataset = get_dataset(dataset_id)
    if not dataset.processed_path:
        raise ValueError("Dataset has no processed records")
    split_assignment: dict[str, str] = {}
    if dataset.split_path and Path(dataset.split_path).is_file():
        split_assignment = json.loads(Path(dataset.split_path).read_text(encoding="utf-8")).get(
            "sample_to_split", {}
        )
    records: list[dict[str, Any]] = []
    total = 0
    with Path(dataset.processed_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = record.get("sample_id")
            record_split = split_assignment.get(sample_id, "unknown")
            if split and record_split != split:
                continue
            total += 1
            if total <= offset:
                continue
            if len(records) >= limit:
                continue
            metadata = record.get("metadata") or {}
            records.append(
                {
                    "sample_id": sample_id,
                    "split": record_split,
                    "text_preview": (record.get("text") or "")[:1200],
                    "char_count": len(record.get("text") or ""),
                    "language": metadata.get("programming_language"),
                    "category": metadata.get("task_category"),
                    "content_type": metadata.get("content_type"),
                    "token_count": metadata.get("token_count"),
                    "path": metadata.get("path"),
                    "repository_id": metadata.get("repository_id"),
                    "source_url": metadata.get("source_url"),
                    "license": metadata.get("license_spdx") or metadata.get("license_name"),
                    "start_line": metadata.get("start_line"),
                    "end_line": metadata.get("end_line"),
                }
            )
    return {"total": total, "limit": limit, "offset": offset, "records": records}


def dataset_rejected_records(dataset_id: str, *, limit: int = 100, offset: int = 0) -> dict[str, Any]:
    dataset = get_dataset(dataset_id)
    if not dataset.directory:
        return {"total": 0, "records": []}
    report_path = Path(dataset.directory) / "rejection_report.json"
    entries: list[dict[str, Any]] = []
    if report_path.is_file():
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        entries = payload.get("dataset_level_rejections", [])
    with SessionLocal() as session:
        file_rows = (
            session.query(RepositoryFile)
            .filter(
                RepositoryFile.repository_id.in_(dataset.source_repository_ids),
                RepositoryFile.decision == "rejected",
            )
            .order_by(RepositoryFile.id)
            .limit(2000)
            .all()
        )
        for row in file_rows:
            entries.append(
                {
                    "sample_id": None,
                    "repository_id": row.repository_id,
                    "path": row.path,
                    "reason": f"ingestion:{str(row.reason or 'rejected').split(':', 1)[0]}",
                    "detail": row.reason,
                }
            )
    total = len(entries)
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "records": entries[offset : offset + limit],
    }


def compare_datasets(first_id: str, second_id: str) -> dict[str, Any]:
    first = get_dataset(first_id)
    second = get_dataset(second_id)
    first_stats = first.statistics or {}
    second_stats = second.statistics or {}

    def delta(key: str) -> dict[str, Any]:
        before = first_stats.get(key)
        after = second_stats.get(key)
        numeric = isinstance(before, (int, float)) and isinstance(after, (int, float))
        return {"first": before, "second": after, "delta": (after - before) if numeric else None}

    return {
        "first": {"id": first.id, "label": first.label, "status": first.status},
        "second": {"id": second.id, "label": second.label, "status": second.status},
        "records": delta("records"),
        "tokens": delta("tokens"),
        "splits": {"first": first_stats.get("splits"), "second": second_stats.get("splits")},
        "languages": {
            "first": first_stats.get("language_distribution"),
            "second": second_stats.get("language_distribution"),
        },
        "categories": {
            "first": first_stats.get("category_distribution"),
            "second": second_stats.get("category_distribution"),
        },
        "duplicates": {
            "first": first_stats.get("duplicates"),
            "second": second_stats.get("duplicates"),
        },
    }


def export_dataset(dataset_id: str) -> Path:
    dataset = get_dataset(dataset_id)
    if not dataset.directory:
        raise ValueError("Dataset has no artifacts to export")
    directory = Path(dataset.directory)
    exports = directory / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    destination = exports / f"{dataset.label}.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in (
            "dataset.json",
            "manifest.json",
            "license_manifest.json",
            "statistics.json",
            "duplicate_report.json",
            "rejection_report.json",
            "preprocessing_report.json",
            "split_assignment.json",
            "deduplicated.jsonl",
        ):
            path = directory / name
            if path.is_file():
                archive.write(path, arcname=f"{dataset.label}/{name}")
        for source in (directory / "sources").glob("*.jsonl"):
            archive.write(source, arcname=f"{dataset.label}/sources/{source.name}")
    return destination