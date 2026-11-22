"""Process liveness and run-directory locking.

The first version of the supervisor's lock file used ``os.kill(pid, 0)``,
which is the usual Unix idiom for "does this process exist". **On Windows
it is not a probe at all.** Python implements ``os.kill`` on Windows by
calling ``TerminateProcess`` for every signal except the two console
control events, so ``os.kill(pid, 0)`` *terminates* the process it is
checking.

The consequence was not subtle. A second supervisor started by the
auto-resume launcher read the lock file, ran the probe, and killed the
first supervisor. The first supervisor's trainer was orphaned and kept
running, and the second supervisor started a second trainer. Two trainers
then wrote into the same run directory: duplicate steps in the log, two
writers fighting over the checkpoints, and the GPU at 11.7 GB of 12.2 GB.

This module provides the two things the trainer and the supervisor need:

* :func:`process_is_alive` - a liveness probe that does not disturb the
  process it inspects, on every platform;
* :class:`RunLock` - a lock file whose ownership is checked with that
  probe, so a stale lock from a crashed run is reclaimed and a live one
  is respected.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

#: ``GetExitCodeProcess`` reports this value while a process is still
#: running.
STILL_ACTIVE = 259


def process_is_alive(pid: int) -> bool:
    """Return True when a process with this id is currently running.

    This never signals, terminates or otherwise disturbs the process.
    """

    if pid <= 0:
        return False

    if sys.platform == "win32":
        import ctypes

        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            process_query_limited_information, False, pid
        )
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return exit_code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # The process exists; it simply belongs to another user.
        return True
    except OSError:
        return False
    return True


class RunLock:
    """A lock file that names the process that owns it.

    The lock is *advisory and self-healing*: a lock whose owner is gone is
    stale and is taken over, and a lock whose owner is alive is refused.
    That is what makes it safe for the auto-resume launcher to start a
    supervisor while one is already running.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.acquired = False

    def owner(self) -> int | None:
        """The pid recorded in the lock file, if the lock is live."""

        try:
            pid = int(self.path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None
        return pid if process_is_alive(pid) else None

    def acquire(self) -> bool:
        """Take the lock. Returns False when someone else holds it."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        owner = self.owner()
        if owner is not None:
            return False
        # The previous owner is gone (or the lock is corrupt): take it over.
        self.path.write_text(str(os.getpid()), encoding="utf-8")
        self.acquired = True
        return True

    def release(self) -> None:
        if not self.acquired:
            return
        try:
            if self.owner() == os.getpid():
                self.path.unlink(missing_ok=True)
        except OSError:
            pass
        self.acquired = False

    def __enter__(self) -> "RunLock":
        if not self.acquire():
            raise RuntimeError(f"another process already holds {self.path}")
        return self

    def __exit__(self, *_exception: object) -> None:
        self.release()
