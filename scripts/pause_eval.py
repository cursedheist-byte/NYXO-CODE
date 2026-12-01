"""Pause the trainer at a checkpoint boundary, evaluate, and resume.

The trainer and a GPU evaluation cannot share the card: measured on this
machine, a concurrent evaluation collapsed training from 17,400 tok/s to
824 tok/s and stretched a step from 1.7 s to 28 s. So the evaluation runs
with the trainer stopped.

The pause happens at a checkpoint boundary, so no training progress is lost:
the supervisor is relaunched afterwards and resumes from that checkpoint with
its optimiser state.

Sequence:
    1. wait for ``checkpoint_step_<N>.pt`` and its optimiser file to settle
    2. write the pause marker, with a heartbeat, so the watchdog does not
       restart the trainer while the measurement is running
    3. stop the supervisor first, then the trainer
    4. run the evaluation
    5. relaunch the supervisor and clear the marker

The marker carries the owning pid and is refreshed every 30 seconds by a
background thread. The watchdog treats a marker whose owner is alive as a live
pause whatever its age, so a long evaluation can never be interrupted by the
watchdog reclaiming the card - which is exactly the failure that corrupted two
consecutive measurements earlier.

Usage::

    .venv/Scripts/python.exe scripts/pause_eval.py --step 3750 --tag phase8-v5-step3750
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.modern.pause import PauseMarker  # noqa: E402

SUPERVISOR_DIR = ROOT / "studio" / "workspace" / "supervisor"
PAUSE_MARKER = SUPERVISOR_DIR / "PAUSED"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
LAUNCH_SCRIPT = ROOT / "scripts" / "launch_phase8_v5_run.ps1"


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"{stamp} {message}"
    print(line, flush=True)
    with (SUPERVISOR_DIR / "pause-eval.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def kill_matching(pattern: str) -> int:
    """Stop every python process whose command line contains ``pattern``."""

    result = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "$p = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
            f"Where-Object {{ $_.CommandLine -like '*{pattern}*' }}; "
            "$p | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }; "
            "($p | Measure-Object).Count",
        ],
        capture_output=True,
        text=True,
    )
    try:
        return int(result.stdout.strip() or 0)
    except ValueError:
        return 0


def wait_for_checkpoint(run_dir: Path, step: int, timeout: float) -> Path:
    """Wait until the checkpoint pair for ``step`` is fully written.

    A checkpoint is two files and the optimiser file is the second half of the
    resume point, so both have to be there and the weights file has to have
    stopped growing before the trainer is stopped.
    """

    weights = run_dir / f"checkpoint_step_{step:07d}.pt"
    optimiser = run_dir / f"checkpoint_step_{step:07d}_optimizer.pt"
    deadline = time.time() + timeout
    last_size = -1
    stable_since = None
    while time.time() < deadline:
        if weights.exists() and optimiser.exists():
            size = weights.stat().st_size
            if size == last_size and size > 0:
                if stable_since is None:
                    stable_since = time.time()
                elif time.time() - stable_since >= 5:
                    log(f"checkpoint {weights.name} settled at {size} bytes")
                    return weights
            else:
                stable_since = None
            last_size = size
        time.sleep(5)
    raise TimeoutError(f"checkpoint for step {step} did not appear within {timeout}s")


def heartbeat_loop(marker: PauseMarker, stop: threading.Event) -> None:
    """Refresh the pause marker so the watchdog never treats it as stale."""

    while not stop.wait(30):
        marker.heartbeat("paused by pause_eval.py")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="phase8-multilang-132m-pretrain-v5")
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--wait-timeout", type=float, default=3600.0)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--suite", type=str, default="all")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=140)
    parser.add_argument(
        "--tokenizer",
        default=str(ROOT / "configs" / "tokenizer" / "phase8_byte_level_bpe_32k_v1"),
    )
    parser.add_argument("--dataset-version", default="nyxo-code-multilang-corpus-v1")
    parser.add_argument("--keep-last-checkpoints", type=int, default=8)
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="pause and resume without evaluating (used to test the handshake)",
    )
    args = parser.parse_args()

    run_dir = ROOT / "studio" / "workspace" / "runs" / args.run_id
    weights = wait_for_checkpoint(run_dir, args.step, args.wait_timeout)

    SUPERVISOR_DIR.mkdir(parents=True, exist_ok=True)
    marker = PauseMarker(PAUSE_MARKER)
    marker.write("paused by pause_eval.py")
    log(f"pause marker written (owner pid {marker.owner_pid})")

    stop_heartbeat = threading.Event()
    heart = threading.Thread(
        target=heartbeat_loop, args=(marker, stop_heartbeat), daemon=True
    )
    heart.start()

    # The supervisor has to stop first: if the trainer is killed on its own,
    # the supervisor restarts it and the evaluation collides with it again.
    stopped = kill_matching("run_phase8_pretrain.py")
    log(f"stopped {stopped} supervisor process(es)")
    time.sleep(3)
    stopped += kill_matching("train_modern.py")
    log(f"stopped {stopped} trainer process(es) in total")
    time.sleep(5)

    exit_code = 0
    try:
        if args.skip_evaluation:
            log("skipping the evaluation by request")
        else:
            command = [
                str(PYTHON),
                str(ROOT / "scripts" / "evaluate_modern.py"),
                "--checkpoint",
                str(weights),
                "--tokenizer",
                args.tokenizer,
                "--suite",
                args.suite,
                "--output-tag",
                args.tag,
                "--batch-size",
                str(args.batch_size),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--resume",
            ]
            log("running: " + " ".join(command))
            started = time.time()
            result = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True)
            log(f"evaluation finished in {time.time() - started:.1f}s, exit {result.returncode}")
            (SUPERVISOR_DIR / f"{args.tag}_eval_stdout.log").write_text(
                result.stdout or "", encoding="utf-8"
            )
            (SUPERVISOR_DIR / f"{args.tag}_eval_stderr.log").write_text(
                result.stderr or "", encoding="utf-8"
            )
            if result.returncode != 0:
                log("EVALUATION FAILED")
                log((result.stderr or "").strip()[-2000:])
                exit_code = result.returncode
    finally:
        # The supervisor is relaunched *before* the marker is cleared, so there
        # is never a window in which neither a supervisor nor a marker exists.
        log("relaunching the supervisor")
        # The launch script redirects the supervisor's output into the same two
        # files every time, which truncates them. The previous session's logs
        # are copied aside first so the record of the pause survives.
        for name in ("phase8-v5.out.log", "phase8-v5.err.log"):
            source = SUPERVISOR_DIR / name
            if source.exists() and source.stat().st_size:
                archive = SUPERVISOR_DIR / f"{source.stem}.before-step-{args.step:07d}{source.suffix}"
                archive.write_bytes(source.read_bytes())
        launch = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(LAUNCH_SCRIPT),
                "-Steps",
                "12000",
                "-RunId",
                args.run_id,
                "-DatasetVersion",
                args.dataset_version,
                "-TokenizerVersion",
                Path(args.tokenizer).name,
                "-KeepLastCheckpoints",
                str(args.keep_last_checkpoints),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        log("launch script exit " + str(launch.returncode))
        if launch.stdout:
            log(launch.stdout.strip()[-600:])
        if launch.stderr and launch.stderr.strip():
            log("launch stderr: " + launch.stderr.strip()[-600:])
        time.sleep(8)
        stop_heartbeat.set()
        marker.clear()
        log("pause marker cleared; supervisor relaunched")

    print(
        json.dumps(
            {
                "checkpoint": str(weights),
                "tag": args.tag,
                "suite": args.suite,
                "exit_code": exit_code,
            },
            indent=2,
        )
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
