"""Tests for the Phase-8 training supervisor.

The supervisor is what keeps a multi-hour run alive: it resumes from the
newest checkpoint that can actually be loaded.

Two properties matter, and both were learned the hard way on a machine
that reboots without warning:

* the resume point must be **loadable**, not merely present. A reboot
  during a checkpoint write used to leave a truncated file that the
  supervisor would select and then fail to load, turning a recoverable
  crash into the loss of the whole run;
* a checkpoint without its optimiser state is still a usable resume point
  - the weights and the step counter are restored and the Adam moments
  start from zero. That is a far better outcome than restarting from
  scratch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_phase8_pretrain import is_loadable, newest_resumable_checkpoint  # noqa: E402

from src.model.modern import ModernDecoderOnlyTransformer, ModernModelConfig  # noqa: E402
from src.model.modern.checkpoint import (  # noqa: E402
    ModernCheckpointMetadata,
    save_modern_checkpoint,
)


def _config() -> ModernModelConfig:
    return ModernModelConfig(
        embedding_dim=32,
        ffn_hidden_dim=64,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        max_sequence_length=32,
        vocab_size=64,
    )


def _write_checkpoint(run_dir: Path, step: int, with_optimizer: bool = True) -> Path:
    """Write a real checkpoint, the way the trainer does."""

    model = ModernDecoderOnlyTransformer(_config())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    # Give the optimiser some state so the file is not empty.
    model(input_ids=torch.randint(0, 64, (2, 8))).logits.sum().backward()
    optimizer.step()

    metadata = ModernCheckpointMetadata.build(
        config=model.config,
        training_step=step,
        tokens_seen=step * 100,
        validation_loss=None,
    )
    path = run_dir / f"checkpoint_step_{step:07d}.pt"
    save_modern_checkpoint(
        path, model, metadata, optimizer=optimizer if with_optimizer else None
    )
    return path


def _run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return run_dir


def test_returns_none_when_there_is_no_checkpoint(tmp_path):
    assert newest_resumable_checkpoint(_run_dir(tmp_path)) is None


def test_picks_the_newest_checkpoint_with_an_optimiser(tmp_path):
    run_dir = _run_dir(tmp_path)
    _write_checkpoint(run_dir, 1000)
    _write_checkpoint(run_dir, 2000)
    _write_checkpoint(run_dir, 3000, with_optimizer=False)

    chosen = newest_resumable_checkpoint(run_dir)
    assert chosen is not None
    assert chosen.name == "checkpoint_step_0002000.pt"


def test_ignores_optimizer_files_as_candidates(tmp_path):
    run_dir = _run_dir(tmp_path)
    _write_checkpoint(run_dir, 1000)

    chosen = newest_resumable_checkpoint(run_dir)
    assert chosen is not None
    assert chosen.name == "checkpoint_step_0001000.pt"
    assert not chosen.stem.endswith("_optimizer")


def test_falls_back_to_an_older_checkpoint_when_the_newest_is_damaged(tmp_path):
    """A torn file must not be chosen as the resume point."""

    run_dir = _run_dir(tmp_path)
    _write_checkpoint(run_dir, 1000)
    _write_checkpoint(run_dir, 2000)

    # Simulate a reboot in the middle of a write.
    newest = run_dir / "checkpoint_step_0002000.pt"
    newest.write_bytes(b"not a checkpoint")

    chosen = newest_resumable_checkpoint(run_dir)
    assert chosen is not None
    assert chosen.name == "checkpoint_step_0001000.pt"


def test_falls_back_to_a_weights_only_checkpoint_when_no_optimiser_survives(tmp_path):
    """Losing the Adam moments must not lose the run."""

    run_dir = _run_dir(tmp_path)
    _write_checkpoint(run_dir, 1000, with_optimizer=False)

    chosen = newest_resumable_checkpoint(run_dir)
    assert chosen is not None
    assert chosen.name == "checkpoint_step_0001000.pt"


def test_returns_none_when_every_checkpoint_is_damaged(tmp_path):
    run_dir = _run_dir(tmp_path)
    _write_checkpoint(run_dir, 1000)
    (run_dir / "checkpoint_step_0001000.pt").write_bytes(b"broken")

    assert newest_resumable_checkpoint(run_dir) is None


def test_is_loadable_distinguishes_a_complete_checkpoint_from_a_damaged_one(tmp_path):
    run_dir = _run_dir(tmp_path)
    path = _write_checkpoint(run_dir, 1000)

    assert is_loadable(path, require_optimizer=True) is True

    path.write_bytes(b"broken")
    assert is_loadable(path, require_optimizer=True) is False
    assert is_loadable(path, require_optimizer=False) is False


def test_is_loadable_requires_the_optimizer_when_asked(tmp_path):
    run_dir = _run_dir(tmp_path)
    path = _write_checkpoint(run_dir, 1000, with_optimizer=False)

    assert is_loadable(path, require_optimizer=False) is True
    assert is_loadable(path, require_optimizer=True) is False
