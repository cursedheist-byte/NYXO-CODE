"""Write analytical Phase 5B storage scenarios without acquiring data."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.storage import estimate_coding_storage  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "runs/phase5a_5m/smoke/checkpoint_step_00000006_r1.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "configs/evaluation/phase5b_storage_report.json",
    )
    args = parser.parse_args()
    checkpoint_bytes = args.checkpoint.stat().st_size if args.checkpoint.is_file() else 59_336_795
    gib = 1024**3
    scenarios = [
        estimate_coding_storage(scenario="1 GiB raw corpus", raw_dataset_bytes=1 * gib, checkpoint_bytes=checkpoint_bytes),
        estimate_coding_storage(scenario="10 GiB raw corpus", raw_dataset_bytes=10 * gib, checkpoint_bytes=checkpoint_bytes),
        estimate_coding_storage(scenario="50 GiB raw corpus", raw_dataset_bytes=50 * gib, checkpoint_bytes=checkpoint_bytes),
    ]
    disk = shutil.disk_usage(ROOT)
    result = {
        "schema_version": 1,
        "measurement_type": "analytical_estimate",
        "checkpoint_bytes_used": checkpoint_bytes,
        "available_disk_bytes_at_report": disk.free,
        "scenarios": [scenario.to_dict() for scenario in scenarios],
        "data_acquired": False,
        "notes": [
            "Raw corpus sizes are planning scenarios, not downloaded data.",
            "Multipliers must be replaced by measured corpus/shard ratios after owner-approved acquisition.",
            "Checkpoint count assumes eight retained model/optimizer checkpoints.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
