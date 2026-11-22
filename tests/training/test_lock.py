"""Tests for the process lock.

The supervisor's original lock used ``os.kill(pid, 0)`` to ask "is this
process still alive?". On Windows that call is **not** a probe: Python
implements ``os.kill`` there with ``TerminateProcess``, so the check killed
the very supervisor it was meant to inspect. Its trainer was orphaned and
a second trainer started, and two trainers then wrote into the same run
directory.

These tests pin down the three properties that matter:

* the liveness probe must not disturb the process it inspects;
* a lock whose owner is gone must be reclaimable;
* a lock whose owner is alive must be respected.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from src.training.modern.lock import RunLock, process_is_alive


def _sleep_process() -> subprocess.Popen:
    """Start a process that does nothing but stay alive."""

    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_the_probe_does_not_kill_the_process_it_inspects():
    """This is the bug the module exists to prevent."""

    child = _sleep_process()
    try:
        assert process_is_alive(child.pid) is True
        # Give the operating system a moment to act on a termination.
        time.sleep(0.5)
        assert process_is_alive(child.pid) is True, (
            "the liveness probe terminated the process it was inspecting"
        )
        assert child.poll() is None
    finally:
        child.terminate()
        child.wait(timeout=10)


def test_the_probe_reports_a_dead_process_as_dead():
    child = _sleep_process()
    child.terminate()
    child.wait(timeout=10)
    assert process_is_alive(child.pid) is False


def test_the_probe_rejects_nonsense_pids():
    assert process_is_alive(0) is False
    assert process_is_alive(-1) is False
    assert process_is_alive(2**31 - 1) is False


def test_a_lock_is_taken_and_released(tmp_path):
    lock = RunLock(tmp_path / "run.lock")
    assert lock.acquire() is True
    assert lock.path.exists()
    assert lock.owner() == os.getpid()
    lock.release()
    assert not lock.path.exists()


def test_a_stale_lock_is_reclaimed(tmp_path):
    path = tmp_path / "run.lock"
    child = _sleep_process()
    try:
        path.write_text(str(child.pid), encoding="utf-8")
        assert RunLock(path).owner() == child.pid
    finally:
        child.terminate()
        child.wait(timeout=10)

    # The owner is gone, so the lock must be takeable again.
    lock = RunLock(path)
    assert lock.acquire() is True
    assert lock.owner() == os.getpid()
    lock.release()


def test_a_live_lock_is_respected(tmp_path):
    path = tmp_path / "run.lock"
    child = _sleep_process()
    try:
        path.write_text(str(child.pid), encoding="utf-8")
        lock = RunLock(path)
        assert lock.acquire() is False, "a live lock must not be taken over"
        assert lock.owner() == child.pid
    finally:
        child.terminate()
        child.wait(timeout=10)


def test_a_corrupt_lock_is_treated_as_stale(tmp_path):
    path = tmp_path / "run.lock"
    path.write_text("not a pid", encoding="utf-8")
    lock = RunLock(path)
    assert lock.acquire() is True
    lock.release()


def test_two_locks_on_the_same_path_cannot_both_be_held(tmp_path):
    path = tmp_path / "run.lock"
    first = RunLock(path)
    second = RunLock(path)
    assert first.acquire() is True
    assert second.acquire() is False
    first.release()
    assert second.acquire() is True
    second.release()
