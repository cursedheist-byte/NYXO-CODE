"""Tests for the heartbeat-backed pause marker.

The marker is the handshake between a measurement that needs the GPU alone
and the watchdog that keeps the training run alive. It has to satisfy two
rules at once, and they pull in opposite directions:

* a **live** pause must never be reclaimed - the trainer coming back onto
  the card corrupts the measurement, and it did so twice before this was
  fixed;
* an **abandoned** pause must be reclaimed - otherwise a power-off leaves
  the marker behind and the training run never restarts.

The age of the marker alone cannot tell the two apart, because a genuine
evaluation of the 322-task held-out suite outlives any short expiry
window. The marker therefore names its owner, and the owner is checked for
liveness.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from src.training.modern.pause import PauseMarker


def test_marker_is_created_with_its_owner(tmp_path: Path):
    marker = PauseMarker(tmp_path / "PAUSED")
    marker.write("paused by test")
    assert marker.path.exists()
    assert marker.owner() == os.getpid()


def test_a_live_marker_is_never_stale_however_old(tmp_path: Path):
    """The regression this module exists for.

    The watchdog used a 30-minute window and no owner check. A full
    three-suite evaluation takes longer than that, so the marker went
    stale mid-measurement and the watchdog put the trainer back on the
    card. With the owner recorded, an old-but-live marker is not stale.
    """

    marker = PauseMarker(tmp_path / "PAUSED")
    marker.write("paused by test")
    # Backdate the file well past any plausible expiry window.
    old = time.time() - 86_400
    os.utime(marker.path, (old, old))
    assert not marker.is_stale(expiry_seconds=1)
    assert marker.owner() == os.getpid()


def test_a_marker_whose_owner_is_gone_is_stale(tmp_path: Path):
    """A pause whose owner died must not silence the watchdog for good."""

    marker = PauseMarker(tmp_path / "PAUSED", owner_pid=999_999)
    marker.write("paused by a process that is gone")
    assert marker.owner() is None
    # The marker is backdated rather than expired with a zero window: the
    # system clock on Windows has a resolution of about 15 ms, so a file
    # written a moment ago can have an age of exactly 0.0 and would then
    # compare as *not* older than a zero-second window. The rule under test
    # is "a dead owner falls back to the age rule", and that needs an age
    # that is unambiguously in the past.
    old = time.time() - 3_600
    os.utime(marker.path, (old, old))
    assert marker.is_stale(expiry_seconds=60)


def test_a_marker_with_no_owner_falls_back_to_the_age_rule(tmp_path: Path):
    """An operator-written marker has no pid, so age is the only signal."""

    path = tmp_path / "PAUSED"
    path.write_text("paused by hand\n", encoding="utf-8")
    marker = PauseMarker(path)
    assert marker.owner() is None
    assert not marker.is_stale(expiry_seconds=3600)
    old = time.time() - 86_400
    os.utime(path, (old, old))
    assert marker.is_stale(expiry_seconds=3600)


def test_heartbeat_refreshes_the_timestamp(tmp_path: Path):
    marker = PauseMarker(tmp_path / "PAUSED")
    marker.write("paused by test")
    first = marker.path.stat().st_mtime
    time.sleep(0.05)
    marker.heartbeat("paused by test")
    assert marker.path.stat().st_mtime > first


def test_clear_removes_the_marker(tmp_path: Path):
    marker = PauseMarker(tmp_path / "PAUSED")
    marker.write("paused by test")
    assert marker.path.exists()
    marker.clear()
    assert not marker.path.exists()
    # Clearing twice is not an error: the finally block of the measurement
    # script and the supervisor relaunch race each other.
    marker.clear()


def test_context_manager_writes_and_clears(tmp_path: Path):
    path = tmp_path / "PAUSED"
    with PauseMarker(path) as marker:
        assert path.exists()
        assert marker.owner() == os.getpid()
    assert not path.exists()
