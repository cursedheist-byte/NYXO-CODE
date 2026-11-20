"""Tests for the Phase-8 training supervisor.

The supervisor is what keeps a multi-hour run alive: it resumes from the
newest checkpoint that still has its optimiser state. Only the newest
step keeps that file (the older ones are demoted to weights-only to fit
on disk), so picking the wrong file would either lose the run's progress
or fail to resume at all.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_phase8_pretrain import newest_resumable_checkpoint  # noqa: E402


def _make_run_dir(tmp_path: Path, names: list[str]) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name in names:
        (run_dir / name).write_bytes(b"x")
    return run_dir


def test_returns_none_when_there_is_no_checkpoint(tmp_path):
    run_dir = _make_run_dir(tmp_path, [])
    assert newest_resumable_checkpoint(run_dir) is None


def test_picks_the_newest_checkpoint_with_an_optimiser(tmp_path):
    run_dir = _make_run_dir(
        tmp_path,
        [
            "checkpoint_step_0001000.pt",
            "checkpoint_step_0001000_optimizer.pt",
            "checkpoint_step_0002000.pt",
            "checkpoint_step_0002000_optimizer.pt",
            "checkpoint_step_0003000.pt",
        ],
    )
    chosen = newest_resumable_checkpoint(run_dir)
    assert chosen is not None
    assert chosen.name == "checkpoint_step_0002000.pt"


def test_ignores_a_checkpoint_without_an_optimiser(tmp_path):
    run_dir = _make_run_dir(
        tmp_path,
        [
            "checkpoint_step_0001000.pt",
            "checkpoint_step_0001000_optimizer.pt",
            "checkpoint_step_0002000.pt",
        ],
    )
    chosen = newest_resumable_checkpoint(run_dir)
    assert chosen is not None
    assert chosen.name == "checkpoint_step_0001000.pt"


def test_ignores_optimizer_files_as_candidates(tmp_path):
    run_dir = _make_run_dir(
        tmp_path,
        [
            "checkpoint_step_0001000.pt",
            "checkpoint_step_0001000_optimizer.pt",
        ],
    )
    chosen = newest_resumable_checkpoint(run_dir)
    assert chosen is not None
    assert chosen.name == "checkpoint_step_0001000.pt"
    assert not chosen.stem.endswith("_optimizer")
