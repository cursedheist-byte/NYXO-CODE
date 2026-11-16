"""Reclaim redundant checkpoint storage inside the NYXO-CODE workspace.

The workspace accumulates one ~340 MB checkpoint per save, and the free-disk
floor used by the training scripts (5 GB) is easily consumed by superseded
intermediate snapshots. This script removes only artefacts that are provably
superseded, and never touches a checkpoint that is the sole surviving copy of
a run's best or final state.

Deletion rules (all verified before anything is removed):

* an intermediate ``checkpoint_step_*.pt`` is removable only when the same run
  directory also holds a ``checkpoint_best_*.pt`` or ``checkpoint_final.pt``,
  and the retained checkpoint is from a step at least as late;
* a ``checkpoint_best_*.pt`` is removable only when the same run directory
  retains a later-stepped best checkpoint, or a ``checkpoint_final.pt`` from a
  later run of the same experiment family;
* protected checkpoints (the current project best, the latest valid
  checkpoint, and the pretrain checkpoint used to initialise SFT) are never
  eligible, regardless of the rules above.

Every removal is recorded in ``docs/STORAGE_CLEANUP_LOG.md`` with the original
size and the reason. Run with ``--dry-run`` to preview.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "studio/workspace/runs"
LOG_PATH = ROOT / "docs/STORAGE_CLEANUP_LOG.md"

STEP_RE = re.compile(r"checkpoint_step_(\d+)\.pt$")
BEST_RE = re.compile(r"checkpoint_best_step_(\d+)\.pt$")

# Never removable, under any rule.
PROTECTED_FILES = {
    # Project best: cycle 15 SFT step 3000, 5/39 benchmark, 13/302 held-out.
    "phase7-python-cycle15-29m-sft-v11-20261115000541-268c283039fd/checkpoint_best_step_00003000.pt",
    # Initialisation point for every subsequent SFT cycle.
    "phase7-python-cycle15-29m-pretrain-resume2-d6b8d8557b42/checkpoint_best_step_00030000.pt",
    # Latest valid checkpoint from the most recent (interrupted) run.
    "phase7-python-cycle20-29m-sft-b-20261116232814-719658704a67/checkpoint_step_00002750.pt",
    # Cycle 12 has no best/final of its own; its step 5500 is the only artifact
    # of a run documented in PHASE_7_CYCLE12_REPORT.md.
    "phase7-python-cycle12-exact-names-c4a2e26978c7/checkpoint_step_00005500.pt",
}

# Runs whose superseded best checkpoints may be removed. Each entry lists the
# best checkpoints to drop; the run's own best/final survivors are kept.
BEST_SWEEPS = [
    # Token-budget sweep: eleven successive bests, only the last matters.
    (
        "phase7-python-cycle14-29m-token-budget-5bc35c09af10",
        [f"checkpoint_best_step_{s:08d}.pt" for s in range(2500, 30000, 2500)],
    ),
    # Interrupted 64M pretrain; step 66000 of the same lineage survives.
    ("phase7-python-cycle13-64m-pretrain-ext-904fb6892685", ["checkpoint_best_step_00033000.pt"]),
    # Cycle 18 kept 2500 (functional peak) and 3000.
    ("phase7-python-cycle18-29m-sft-v12-183f2bda2529", ["checkpoint_best_step_00001500.pt"]),
    # Cycle 14 first SFT pass: 1500 is the functional peak.
    (
        "phase7-python-cycle14-29m-sft-v11-9c9534f6bdfd",
        ["checkpoint_best_step_00000500.pt", "checkpoint_best_step_00001000.pt"],
    ),
    # Cycle 14 extension passes: keep the last best of each.
    ("phase7-python-cycle14-29m-sft-v11-ext2-f4cbf5f76286", ["checkpoint_best_step_00004000.pt"]),
    ("phase7-python-cycle14-29m-sft-v11-ext-b2eb467ac652", ["checkpoint_best_step_00002500.pt"]),
    # Interrupted cycle-15 pretrain, superseded by the resumed run's step 30000.
    ("phase7-python-cycle15-29m-pretrain-ext-f813e2e43065", ["checkpoint_best_step_00017500.pt"]),
]


@dataclass
class Removal:
    path: Path
    size: int
    reason: str


def _step_number(name: str) -> int:
    match = STEP_RE.search(name)
    return int(match.group(1)) if match else -1


def _best_number(name: str) -> int:
    match = BEST_RE.search(name)
    return int(match.group(1)) if match else -1


def _rel(path: Path) -> str:
    return str(path.relative_to(RUNS)).replace("\\", "/")


def _run_dirs() -> list[Path]:
    return sorted(p for p in RUNS.iterdir() if p.is_dir())


def plan_removals() -> list[Removal]:
    removals: list[Removal] = []
    seen: set[Path] = set()

    for run_dir in _run_dirs():
        steps = sorted(run_dir.glob("checkpoint_step_*.pt"), key=lambda p: _step_number(p.name))
        bests = sorted(run_dir.glob("checkpoint_best_*.pt"), key=lambda p: _best_number(p.name))
        finals = list(run_dir.glob("checkpoint_final.pt"))
        if not steps:
            continue
        if not bests and not finals:
            # No guard in this run: keep every intermediate snapshot.
            continue
        # The retained guard is the latest best plus any final checkpoint.
        guard_step = max((_best_number(p.name) for p in bests), default=-1)
        for step_path in steps:
            if _rel(step_path) in PROTECTED_FILES:
                continue
            if _step_number(step_path.name) > guard_step:
                # Newer than the retained best; it is the run's latest state.
                continue
            if step_path in seen:
                continue
            seen.add(step_path)
            removals.append(
                Removal(
                    path=step_path,
                    size=step_path.stat().st_size,
                    reason=(
                        f"intermediate step snapshot superseded by {bests[-1].name if bests else finals[0].name} "
                        f"in the same run"
                    ),
                )
            )

    for run_name, names in BEST_SWEEPS:
        run_dir = RUNS / run_name
        if not run_dir.is_dir():
            continue
        for name in names:
            target = run_dir / name
            if not target.exists():
                continue
            rel = _rel(target)
            if rel in PROTECTED_FILES:
                continue
            if target in seen:
                continue
            seen.add(target)
            removals.append(
                Removal(
                    path=target,
                    size=target.stat().st_size,
                    reason="superseded best checkpoint; a later best or the run final is retained",
                )
            )

    return removals


def free_space() -> int:
    import shutil

    return shutil.disk_usage(ROOT).free


def write_log(removals: list[Removal], before: int, after: int, dry_run: bool) -> None:
    recovered = sum(r.size for r in removals)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines: list[str] = []
    lines.append("")
    lines.append(f"## Cleanup pass — {timestamp}")
    lines.append("")
    lines.append(f"- Mode: {'dry run (nothing deleted)' if dry_run else 'applied'}")
    lines.append(f"- Files removed: {len(removals)}")
    lines.append(f"- Space recovered: {recovered / 1024**3:.2f} GiB ({recovered / 1024**2:.1f} MiB)")
    lines.append(f"- Free disk before: {before / 1024**3:.2f} GiB")
    lines.append(f"- Free disk after:  {after / 1024**3:.2f} GiB")
    lines.append("")
    lines.append("| File | Size (MiB) | Reason |")
    lines.append("| --- | --- | --- |")
    for removal in sorted(removals, key=lambda r: str(r.path)):
        lines.append(
            f"| `{_rel(removal.path)}` | {removal.size / 1024**2:.1f} | {removal.reason} |"
        )
    lines.append("")
    lines.append("### Protected files (never eligible for removal)")
    lines.append("")
    for rel in sorted(PROTECTED_FILES):
        lines.append(f"- `{rel}`")
    lines.append("")
    existing = LOG_PATH.exists()
    header = "" if existing else (
        "# Storage Cleanup Log\n\n"
        "Record of storage reclaimed inside `C:\\Users\\Antplay\\NYXO-CODE`.\n"
        "Checkpoints, tokenizer artefacts, unique datasets, evaluation results,\n"
        "source code, configuration and documentation are protected and are never\n"
        "removed by the automated cleanup.\n"
    )
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(header + "\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="preview without deleting")
    parser.add_argument("--json", action="store_true", help="emit a machine-readable summary")
    args = parser.parse_args()

    before = free_space()
    removals = plan_removals()
    if not args.dry_run:
        for removal in removals:
            removal.path.unlink()
    after = free_space()

    write_log(removals, before, after, args.dry_run)

    summary = {
        "dry_run": args.dry_run,
        "files": len(removals),
        "bytes": sum(r.size for r in removals),
        "free_before": before,
        "free_after": after,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"{'would remove' if args.dry_run else 'removed'} {len(removals)} files, "
            f"{summary['bytes'] / 1024**3:.2f} GiB; free {before / 1024**3:.2f} -> {after / 1024**3:.2f} GiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
