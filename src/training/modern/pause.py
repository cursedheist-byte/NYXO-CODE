"""The pause marker that keeps the trainer off the GPU during an evaluation.

The watchdog (``scripts/watchdog_phase8.ps1``) relaunches the supervisor
whenever it is not running, which is what protects the training run from a
power-off. That protection is also what makes an evaluation dangerous: if
the watchdog puts the trainer back while a measurement is on the card, the
two fight for the GPU and both numbers become meaningless.

The marker is the handshake. The process that wants the card alone writes
``PAUSED``; the watchdog sees it and does not relaunch the supervisor.

**A marker that is not refreshed is ambiguous.** The marker exists for two
reasons at once:

* it tells a *live* watchdog that a pause is in progress, and
* it tells a watchdog that starts *after* a power-off that the pause is over.

Only the second reading needs the marker to expire. The first one must not:
an evaluation of the 322-task held-out suite takes far longer than any
reasonable expiry window, so an expiry rule that fires during a real
evaluation relaunches the trainer in the middle of the measurement. That is
not hypothetical - it happened, and it corrupted two consecutive
comparisons (the watchdog log records the marker going stale at 30 minutes
old and the supervisor being relaunched 61 seconds later, while the
evaluation was still running).

So the marker carries a **heartbeat**: the process that holds the pause
refreshes the file while it works, and the watchdog only treats a marker as
stale when it has *stopped being refreshed*. A pause in progress is
therefore never mistaken for a stale one, and a pause whose owner died is
still reclaimed.

The freshness rule is deliberately conservative: the marker is considered
stale only when it is older than the expiry window **and** the file's content
does not name a process that is still alive. A marker with no owner recorded
- the shape an operator or an older script would leave - falls back to the
age rule alone, which is what the previous behaviour did.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from .lock import process_is_alive


class PauseMarker:
    """A heartbeat-backed pause marker.

    ``write`` creates or refreshes the marker and records the owning pid.
    ``heartbeat`` refreshes it again; calling it on a timer is what keeps a
    long pause alive. ``clear`` removes it, which is the normal way to end a
    pause: the supervisor is relaunched first, so there is never a window in
    which no supervisor and no marker exist.
    """

    def __init__(self, path: str | Path, owner_pid: int | None = None) -> None:
        self.path = Path(path)
        self.owner_pid = owner_pid if owner_pid is not None else os.getpid()

    def write(self, message: str = "paused") -> None:
        """Create or refresh the marker, recording the owning process."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            f"{message}\npid={self.owner_pid}\nrefreshed={time.time():.3f}\n",
            encoding="utf-8",
        )

    def heartbeat(self, message: str = "paused") -> None:
        """Refresh the marker. Cheap enough to call after every batch."""

        try:
            self.write(message)
        except OSError:
            # A marker that cannot be written is not worth failing the
            # measurement over; the watchdog's own age rule is the backstop.
            pass

    def clear(self) -> None:
        """Remove the marker."""

        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass

    def owner(self) -> int | None:
        """The pid recorded in the marker, if it is still running."""

        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError:
            return None
        for line in text.splitlines():
            if line.startswith("pid="):
                try:
                    pid = int(line.split("=", 1)[1].strip())
                except ValueError:
                    return None
                return pid if process_is_alive(pid) else None
        return None

    def is_stale(self, expiry_seconds: float) -> bool:
        """Whether the marker may be treated as expired.

        A marker whose owner is still running is never stale, whatever its
        age. A marker with no readable owner falls back to the age rule.
        """

        if self.owner() is not None:
            return False
        try:
            age = time.time() - self.path.stat().st_mtime
        except OSError:
            return True
        return age > expiry_seconds

    def __enter__(self) -> "PauseMarker":
        self.write()
        return self

    def __exit__(self, *_exception: object) -> None:
        self.clear()
