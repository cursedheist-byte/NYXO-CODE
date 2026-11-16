"""Prepare only the approved original Phase 4 synthetic fixture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.data import (  # noqa: E402
    DatasetManifest,
    DeduplicationConfig,
    PreprocessingConfig,
    SplitConfig,
    deduplicate_samples,
    iter_prepared_samples,
    preprocess_jsonl,
    split_samples,
)
from src.training.storage import build_storage_report, estimate_processed_size  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/data/phase4_synthetic_manifest.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets/processed/phase4_synthetic_v0_1_0")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument("--validation-ratio", type=float, default=0.125)
    parser.add_argument("--test-ratio", type=float, default=0.125)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = DatasetManifest.load(args.manifest)
    manifest.validate(require_approved=True)
    source_path = ROOT / manifest.sources[0].source_locator
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_path = output_dir / "processed.jsonl"
    estimated_processed_bytes = estimate_processed_size(
        source_path,
        manifest.sources[0].file_or_sample_count,
        manifest.sources[0].file_or_sample_count,
    )
    report = preprocess_jsonl(
        source_path,
        processed_path,
        manifest,
        PreprocessingConfig(version=manifest.preprocessing_version),
        project_root=ROOT,
        strict=True,
    )
    (output_dir / "preprocessing_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    samples = tuple(iter_prepared_samples(processed_path))
    deduplication = deduplicate_samples(samples, DeduplicationConfig())
    (output_dir / "deduplication_report.json").write_text(
        json.dumps(deduplication.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    split = split_samples(
        samples,
        manifest_id=manifest.manifest_id,
        dataset_version=manifest.dataset_version,
        config=SplitConfig(
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        ),
        deduplication=deduplication,
    )
    split.save_immutable(output_dir / "split_assignment.json")
    storage = build_storage_report(
        raw_path=source_path,
        processed_path=processed_path,
        checkpoint_path=ROOT / "runs/phase4_synthetic",
        cache_path=ROOT / "datasets/cache",
        generated_at_utc=manifest.created_at,
        estimated_processed_bytes=estimated_processed_bytes,
    )
    storage.save(output_dir / "storage_report.json")
    print(
        json.dumps(
            {
                "processed_path": str(processed_path),
                "records_accepted": report.records_accepted,
                "records_rejected": report.records_rejected,
                "exact_duplicate_groups": len(deduplication.exact_groups),
                "near_duplicate_pairs": len(deduplication.near_duplicate_pairs),
                "split_id": split.split_id,
                "split_counts": split.counts,
                "output_dir": str(output_dir),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
