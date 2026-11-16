"""Write a non-destructive Phase 4 storage usage report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.storage import build_storage_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "tests/fixtures/phase4_synthetic_samples.jsonl")
    parser.add_argument("--processed", type=Path, default=ROOT / "datasets/processed/phase4_synthetic_v0_1_0")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "runs/phase4_synthetic")
    parser.add_argument("--cache", type=Path, default=ROOT / "datasets/cache")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/phase4_storage_report.json")
    args = parser.parse_args()
    report = build_storage_report(
        raw_path=args.raw,
        processed_path=args.processed,
        checkpoint_path=args.checkpoints,
        cache_path=args.cache,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    report.save(args.output)
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
