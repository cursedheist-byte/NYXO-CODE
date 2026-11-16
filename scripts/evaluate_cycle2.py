"""Cycle 2 evaluation: 8K tokenizer, prompt-masked instruction fine-tune.

Reuses the Cycle 1 harness (same 54-task held-out instruction suite built from
the test split, same published 25-task regression suite) but points it at the
8K tokenizer, the v2 instruction dataset and the Cycle 2 checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for entry in (ROOT, SCRIPTS):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import evaluate_cycle1 as E  # noqa: E402

PRETRAIN_CHECKPOINT = (
    ROOT / "studio/workspace/runs/phase7-cycle2-8k-ba170e7334af/checkpoint_final.pt"
)
INSTRUCT_RUN_GLOB = "phase7-cycle2-instruct-*"


def _step(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[-1])


def _discover() -> tuple[dict, ...]:
    entries = [
        {"label": "pretrain_8k_step4905", "path": PRETRAIN_CHECKPOINT, "decoding": "improved"}
    ]
    runs = sorted(
        (ROOT / "studio/workspace/runs").glob(INSTRUCT_RUN_GLOB),
        key=lambda path: path.stat().st_mtime,
    )
    if not runs:
        return tuple(entries)
    run_dir = runs[-1]
    best = sorted(run_dir.glob("checkpoint_best_step_*.pt"), key=_step)
    last_best_step = None
    for path in best[-2:]:
        last_best_step = _step(path)
        entries.append(
            {"label": f"cycle2_best_step{last_best_step}", "path": path, "decoding": "improved"}
        )
    final = run_dir / "checkpoint_final.pt"
    summary_path = run_dir / "run_summary.json"
    final_step = None
    if summary_path.is_file():
        final_step = json.loads(summary_path.read_text(encoding="utf-8")).get("global_step")
    if final.is_file() and (
        last_best_step is None or (final_step is not None and final_step > last_best_step)
    ):
        entries.append({"label": "cycle2_final", "path": final, "decoding": "improved"})
    return tuple(entries)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", action="append", default=None)
    parser.add_argument("--skip-loss", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    E.TOKENIZER_DIR = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
    E.INSTRUCT_DIR = ROOT / "studio/workspace/datasets/nyxo-code-instruct-v2-8k"
    E.EVAL_VERSION = "phase7-cycle2-v1"
    E.CHECKPOINTS = _discover()
    print("checkpoints: " + ", ".join(entry["label"] for entry in E.CHECKPOINTS))
    sys.argv = [sys.argv[0]]
    if args.skip_loss:
        sys.argv.append("--skip-loss")
    if args.quick:
        sys.argv.append("--quick")
    if args.label:
        sys.argv.extend(["--checkpoints", *args.label])
    return E.main()


if __name__ == "__main__":
    raise SystemExit(main())
