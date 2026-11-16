"""Safe Git CLI integration using explicit argument lists and cancellable subprocesses."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from .security import ValidatedSource

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_CREDENTIAL_PATTERN = re.compile(r"(https?://)[^/\s@]+@", re.IGNORECASE)
_TOKEN_QUERY_PATTERN = re.compile(r"([?&](?:token|access_token|private_token|password)=)[^&\s]+", re.IGNORECASE)

TRANSIENT_GIT_MARKERS = (
    "could not resolve host",
    "connection timed out",
    "connection reset",
    "connection refused",
    "operation timed out",
    "early eof",
    "rpc failed",
    "the remote end hung up",
    "tls handshake",
    "network is unreachable",
    "temporary failure",
    "502",
    "503",
    "504",
)

PERMANENT_GIT_MARKERS = (
    "repository not found",
    "authentication failed",
    "permission denied",
    "access denied",
    "not authorized",
    "could not read username",
    "invalid username or password",
    "terminal prompts disabled",
)


class GitCommandError(RuntimeError):
    """Raised when a Git command fails or exceeds its timeout."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int | None = None,
        stderr: str = "",
        timed_out: bool = False,
        cancelled: bool = False,
        command: str = "",
        duration_ms: int = 0,
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.stderr = stderr
        self.timed_out = timed_out
        self.cancelled = cancelled
        self.command = command
        self.duration_ms = duration_ms

    @property
    def transient(self) -> bool:
        if self.timed_out:
            return True
        lowered = self.stderr.lower()
        if any(marker in lowered for marker in PERMANENT_GIT_MARKERS):
            return False
        return any(marker in lowered for marker in TRANSIENT_GIT_MARKERS)


@dataclass(frozen=True)
class RepositoryMetadata:
    default_branch: str
    commit_hash: str
    commit_date: str
    worktree_bytes: int
    file_count: int


@dataclass(frozen=True)
class CloneState:
    valid: bool
    empty: bool
    head: str | None
    reason: str | None
    tracked_files: int = 0


@dataclass(frozen=True)
class CloneReport:
    exit_code: int
    duration_ms: int
    stderr: str


def _safe_environment() -> dict[str, str]:
    environment = dict(os.environ)
    environment.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "echo",
            "GCM_INTERACTIVE": "never",
            "GIT_CONFIG_NOSYSTEM": "1",
            "LC_ALL": "C",
            "LANG": "C",
        }
    )
    for key in ("GIT_SSH_COMMAND", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM"):
        environment.pop(key, None)
    return environment


def sanitize_git_text(text: str) -> str:
    cleaned = _CREDENTIAL_PATTERN.sub(r"\1***@", text)
    cleaned = _TOKEN_QUERY_PATTERN.sub(r"\1***", cleaned)
    cleaned = cleaned.replace("\r", " ").replace("\n", " ").strip()
    if len(cleaned) > 2000:
        cleaned = cleaned[:2000] + "…"
    return cleaned


def _terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                check=False,
                timeout=10,
            )
        else:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
    except Exception:  # noqa: BLE001 - best effort cleanup
        try:
            process.kill()
        except Exception:  # noqa: BLE001
            pass


def run_git(
    arguments: list[str],
    *,
    cwd: Path | None = None,
    timeout: int = 120,
    check: bool = True,
    cancel_check: Callable[[], None] | None = None,
    heartbeat: Callable[[], None] | None = None,
) -> subprocess.CompletedProcess[str]:
    command = ["git", "-c", "core.longpaths=true", *arguments]
    started = time.monotonic()
    stdout_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    try:
        process = subprocess.Popen(
            command,
            cwd=str(cwd) if cwd else None,
            stdout=stdout_file,
            stderr=stderr_file,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_safe_environment(),
            creationflags=_CREATE_NO_WINDOW,
        )
    except FileNotFoundError as exc:
        stdout_file.close()
        stderr_file.close()
        raise GitCommandError("Git is not available on PATH", command="git") from exc
    except Exception:
        stdout_file.close()
        stderr_file.close()
        raise

    deadline = started + timeout
    last_heartbeat = started
    try:
        while process.poll() is None:
            now = time.monotonic()
            if cancel_check is not None:
                try:
                    cancel_check()
                except BaseException:
                    _terminate(process)
                    raise
            if now >= deadline:
                _terminate(process)
                raise GitCommandError(
                    f"Git command timed out after {timeout}s: git {arguments[0]}",
                    timed_out=True,
                    command=f"git {arguments[0]}",
                    duration_ms=int((time.monotonic() - started) * 1000),
                )
            if heartbeat is not None and now - last_heartbeat >= 2.0:
                heartbeat()
                last_heartbeat = now
            time.sleep(0.15)
        exit_code = process.returncode or 0
    finally:
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read()
        stderr = stderr_file.read()
        stdout_file.close()
        stderr_file.close()
        duration_ms = int((time.monotonic() - started) * 1000)

    completed = subprocess.CompletedProcess(
        command, exit_code, stdout=stdout, stderr=sanitize_git_text(stderr)
    )
    if check and exit_code != 0:
        raise GitCommandError(
            f"git {arguments[0]} failed ({exit_code}): {sanitize_git_text(stderr) or 'unknown Git error'}",
            exit_code=exit_code,
            stderr=sanitize_git_text(stderr),
            command=f"git {arguments[0]}",
            duration_ms=duration_ms,
        )
    return completed


def clone_repository(
    source: ValidatedSource,
    destination: Path,
    *,
    timeout: int,
    cancel_check: Callable[[], None] | None = None,
    heartbeat: Callable[[], None] | None = None,
) -> CloneReport:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise GitCommandError("Clone destination already exists")
    # Local fixtures clone from the validated path directly; the file:// URL is
    # recorded for provenance but is not a portable clone source on Windows.
    clone_source = str(source.local_path) if source.local_path is not None else source.url
    arguments = [
        "clone",
        "--depth",
        "1",
        "--single-branch",
        "--no-tags",
        "--no-recurse-submodules",
        "--quiet",
        clone_source,
        str(destination),
    ]
    started = time.monotonic()
    completed = run_git(
        arguments,
        timeout=timeout,
        check=False,
        cancel_check=cancel_check,
        heartbeat=heartbeat,
    )
    duration_ms = int((time.monotonic() - started) * 1000)
    if completed.returncode != 0:
        raise GitCommandError(
            f"Repository clone failed: {completed.stderr or 'unknown Git error'}",
            exit_code=completed.returncode,
            stderr=completed.stderr,
            command="git clone",
            duration_ms=duration_ms,
        )
    return CloneReport(
        exit_code=completed.returncode,
        duration_ms=duration_ms,
        stderr=completed.stderr,
    )


def verify_clone(repository_path: Path) -> CloneState:
    """Verify that a clone has a usable Git directory and a checked-out commit."""

    if not repository_path.is_dir():
        return CloneState(False, False, None, "Clone directory does not exist")
    if not (repository_path / ".git").exists():
        return CloneState(False, False, None, "Clone directory has no .git metadata")
    try:
        inside = run_git(
            ["rev-parse", "--is-inside-work-tree"], cwd=repository_path, timeout=30, check=False
        )
        if inside.returncode != 0:
            return CloneState(
                False, False, None, f"Not a Git working tree: {inside.stderr or 'rev-parse failed'}"
            )
        head = run_git(["rev-parse", "--verify", "HEAD"], cwd=repository_path, timeout=30, check=False)
        if head.returncode != 0:
            objects = run_git(
                ["rev-list", "--all", "--count"], cwd=repository_path, timeout=30, check=False
            )
            if objects.returncode == 0 and objects.stdout.strip() in {"", "0"}:
                return CloneState(False, True, None, "Repository is empty (no commits)")
            return CloneState(False, False, None, "Clone has no HEAD commit; clone may be incomplete")
        status = run_git(["status", "--porcelain"], cwd=repository_path, timeout=60, check=False)
        if status.returncode != 0:
            return CloneState(
                False,
                False,
                None,
                f"Clone working tree is unreadable: {status.stderr or 'git status failed'}",
            )
        tracked = run_git(
            ["-c", "core.quotepath=false", "ls-files", "-z"],
            cwd=repository_path,
            timeout=300,
            check=False,
        )
        if tracked.returncode != 0:
            return CloneState(False, False, None, "Unable to enumerate clone files")
        return CloneState(
            True,
            False,
            head.stdout.strip(),
            None,
            tracked_files=len([item for item in tracked.stdout.split("\x00") if item]),
        )
    except GitCommandError as exc:
        return CloneState(False, exc.timed_out, None, str(exc))


def repository_metadata(repository_path: Path) -> RepositoryMetadata:
    commit_hash = run_git(["rev-parse", "HEAD"], cwd=repository_path).stdout.strip()
    branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repository_path).stdout.strip()
    if not branch or branch == "HEAD":
        branch = "detached"
    commit_date = run_git(
        ["show", "-s", "--format=%cI", "HEAD"], cwd=repository_path
    ).stdout.strip()
    total_bytes = 0
    file_count = 0
    for root, directories, files in os.walk(repository_path):
        directories[:] = [name for name in directories if name != ".git"]
        for filename in files:
            path = Path(root) / filename
            try:
                if path.is_symlink():
                    continue
                total_bytes += path.stat().st_size
                file_count += 1
            except OSError:
                continue
    return RepositoryMetadata(branch, commit_hash, commit_date, total_bytes, file_count)


def list_tracked_files(
    repository_path: Path, cancel_check: Callable[[], None] | None = None
) -> list[str]:
    completed = run_git(
        ["-c", "core.quotepath=false", "ls-files", "-z"],
        cwd=repository_path,
        timeout=300,
        check=False,
        cancel_check=cancel_check,
    )
    if completed.returncode != 0:
        raise GitCommandError(
            f"Unable to enumerate repository files: {completed.stderr}",
            exit_code=completed.returncode,
            stderr=completed.stderr,
        )
    return [item for item in completed.stdout.split("\x00") if item]


def source_host(url: str) -> str:
    if url.startswith("file://"):
        return "local-fixture"
    return urlsplit(url).hostname or "unknown"
