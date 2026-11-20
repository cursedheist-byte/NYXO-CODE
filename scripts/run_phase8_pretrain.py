"""Supervise the Phase-8 pretraining run.

The trainer is resumable: every step checkpoint carries the weights, the
optimiser state and the step counter, so a run that dies can be picked up
from the newest checkpoint on disk. This supervisor wraps the trainer in
that loop, because the previous training programme died silently twice
(the trainer process and its watchdog exited together at 23:38 on
2026-11-16, and the run was never evaluated).

Responsibilities:

* run the trainer, restarting it from the newest resumable checkpoint if
  it exits before completing;
* refuse to start a second instance (a lock file);
* keep the disk floor in view - the trainer refuses to start when the
  disk is too full, and this supervisor refuses to *restart* in that
  case, because a restart that immediately fails is a loop;
* log every attempt to its own JSONL file and to stdout.

Usage::

    .venv/Scripts/python.exe scripts/run_phase8_pretrain.py \\
        --config configs/model/modern_132m_ctx1024.json \\
        --dataset-dir studio/workspace/datasets/nyxo-code-multilang-corpus-v1 \\
        --tokenizer configs/tokenizer/phase8_byte_level_bpe_32k_v1 \\
        --steps 12000 --run-id phase8-multilang-132m-pretrain
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAINER = ROOT / "scripts/train_modern.py"


def newest_resumable_checkpoint(run_dir: Path) -> Path | None:
    """The newest step checkpoint that still has its optimiser state.

    Only the newest step keeps the optimiser file (the older ones are
    demoted to weights-only to save disk), so this is the resume point.
    """

    best: Path | None = None
    best_step = -1
    for path in run_dir.glob("checkpoint_step_*.pt"):
        if path.stem.endswith("_optimizer"):
            continue
        if not path.with_name(path.stem + "_optimizer.pt").exists():
            continue
        digits = "".join(character for character in path.stem if character.isdigit())
        step = int(digits) if digits else 0
        if step > best_step:
            best_step = step
            best = path
    return best


def free_bytes(path: Path) -> int:
    import shutil

    return shutil.disk_usage(path).free


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "studio/workspace/runs")
    parser.add_argument("--max-restarts", type=int, default=20)
    parser.add_argument("--restart-delay", type=float, default=30.0)
    parser.add_argument("--min-free-disk", type=int, default=2_000_000_000)
    parser.add_argument("--log-dir", type=Path, default=ROOT / "studio/workspace/supervisor")
    args, extra = parser.parse_known_args()

    args.log_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    lock_path = args.log_dir / f"{args.run_id}.lock"
    if lock_path.exists():
        try:
            pid = int(lock_path.read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
        except (ValueError, OSError):
            lock_path.unlink(missing_ok=True)
        else:
            print(f"another supervisor is already running (pid {pid})", flush=True)
            return 1
    lock_path.write_text(str(os.getpid()), encoding="utf-8")

    event_log = args.log_dir / f"{args.run_id}.jsonl"

    def log(event: str, **payload: object) -> None:
        record = {"event": event, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        record.update(payload)
        with event_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
        print(json.dumps(record, default=str), flush=True)

    try:
        command = [
            sys.executable,
            str(TRAINER),
            "--config", str(args.config),
            "--dataset-dir", str(args.dataset_dir),
            "--tokenizer", str(args.tokenizer),
            "--run-id", args.run_id,
            "--steps", str(args.steps),
            "--output-root", str(args.output_root),
            "--min-free-disk", str(args.min_free_disk),
            *extra,
        ]

        for attempt in range(args.max_restarts + 1):
            resume = newest_resumable_checkpoint(run_dir)
            if resume is not None:
                command = command + ["--resume", str(resume)]
                log("resuming", attempt=attempt, checkpoint=str(resume))
            else:
                log("starting", attempt=attempt)

            free = free_bytes(run_dir)
            if free < args.min_free_disk:
                log("insufficient_disk", attempt=attempt, free_bytes=free)
                return 1

            started = time.perf_counter()
            result = subprocess.run(command, cwd=str(ROOT))
            elapsed = time.perf_counter() - started
            log(
                "trainer_exited",
                attempt=attempt,
                returncode=result.returncode,
                elapsed_seconds=round(elapsed, 1),
            )

            if result.returncode == 0:
                log("completed", attempts=attempt + 1)
                return 0

            if attempt >= args.max_restarts:
                log("giving_up", attempts=attempt + 1)
                return result.returncode

            log("restarting_in", seconds=args.restart_delay)
            time.sleep(args.restart_delay)
        return 1
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
