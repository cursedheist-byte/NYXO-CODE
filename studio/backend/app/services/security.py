"""URL validation, path containment, and untrusted-content scanning."""

from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from ..config import Settings


class UnsafeSourceError(ValueError):
    """Raised when a repository URL or filesystem path is not permitted."""


@dataclass(frozen=True)
class ValidatedSource:
    url: str
    name: str
    kind: str
    local_path: Path | None = None


_NAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
_PRIVATE_HOST_SUFFIXES = (".local", ".internal", ".localhost", ".home.arpa")


def _host_is_public(host: str) -> bool:
    lowered = host.lower().rstrip(".")
    if lowered in {"localhost", "localhost.localdomain"} or lowered.endswith(_PRIVATE_HOST_SUFFIXES):
        return False
    try:
        addresses = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise UnsafeSourceError(f"Repository host cannot be resolved: {host}") from exc
    for address in addresses:
        ip_text = address[4][0]
        try:
            ip = ipaddress.ip_address(ip_text)
        except ValueError:
            continue
        if not ip.is_global:
            return False
    return True


def _repository_name(path: str) -> str:
    segment = path.rstrip("/").split("/")[-1]
    if segment.endswith(".git"):
        segment = segment[:-4]
    segment = _NAME_PATTERN.sub("-", segment).strip("-._")
    return (segment or "repository")[:120]


def validate_repository_url(raw: str, settings: Settings) -> ValidatedSource:
    value = (raw or "").strip()
    if not value:
        raise UnsafeSourceError("Repository URL is empty")
    if len(value) > 2048:
        raise UnsafeSourceError("Repository URL is too long")
    if any(character.isspace() or ord(character) < 32 for character in value):
        raise UnsafeSourceError("Repository URL contains whitespace or control characters")

    lowered = value.lower()
    if lowered.startswith("file://") or (settings.allow_local_imports and Path(value).exists()):
        if not settings.allow_local_imports:
            raise UnsafeSourceError("Local repository imports are disabled")
        if lowered.startswith("file://"):
            local_path = Path(urlsplit(value).path)
        else:
            local_path = Path(value)
        local_path = local_path.resolve()
        root = (settings.local_import_root or settings.workspace_dir / "fixtures").resolve()
        try:
            local_path.relative_to(root)
        except ValueError as exc:
            raise UnsafeSourceError("Local repositories must live inside the configured fixture root") from exc
        if not local_path.is_dir() or not (local_path / ".git").exists():
            raise UnsafeSourceError("Local repository path is not a Git repository")
        return ValidatedSource(
            url=f"file://{local_path.as_posix()}",
            name=_repository_name(local_path.name),
            kind="local_fixture",
            local_path=local_path,
        )

    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeSourceError("Only http(s) Git URLs are accepted")
    if parsed.username or parsed.password:
        raise UnsafeSourceError("Repository URLs must not embed credentials")
    if parsed.fragment:
        raise UnsafeSourceError("Repository URLs must not include fragments")
    host = parsed.hostname
    if not host:
        raise UnsafeSourceError("Repository URL has no host")
    if ":" in host:
        raise UnsafeSourceError("IPv6 literal repository hosts are not accepted")
    try:
        ip = ipaddress.ip_address(host)
        if not ip.is_global:
            raise UnsafeSourceError("Private or loopback repository hosts are not accepted")
    except ValueError:
        if not _host_is_public(host):
            raise UnsafeSourceError("Private, loopback, or link-local repository hosts are not accepted")
    if not parsed.path or parsed.path.strip("/") == "":
        raise UnsafeSourceError("Repository URL has no repository path")
    name = _repository_name(parsed.path)
    return ValidatedSource(url=value, name=name, kind="remote")


def assert_within(path: str | Path, root: str | Path) -> Path:
    resolved = Path(path).resolve()
    root_resolved = Path(root).resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise UnsafeSourceError(f"Path escapes the permitted root: {path}") from exc
    return resolved


def repository_directory(settings: Settings, repository_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", repository_id or ""):
        raise UnsafeSourceError("Invalid repository identifier")
    return assert_within(settings.workspace_dir / "repos" / repository_id, settings.workspace_dir)


def dataset_directory(settings: Settings, dataset_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", dataset_id or ""):
        raise UnsafeSourceError("Invalid dataset identifier")
    return assert_within(settings.workspace_dir / "datasets" / dataset_id, settings.workspace_dir)


def run_directory(settings: Settings, run_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", run_id or ""):
        raise UnsafeSourceError("Invalid training run identifier")
    return assert_within(settings.workspace_dir / "runs" / run_id, settings.workspace_dir)


_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("stripe_secret", re.compile(r"\bsk_live_[0-9A-Za-z]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("bearer_token", re.compile(r"(?i)\bauthorization\s*:\s*bearer\s+[A-Za-z0-9._~+/-]{20,}=*")),
    (
        "connection_string_password",
        re.compile(r"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^\s:/@]+:[^\s/@]+@"),
    ),
)

_GENERIC_ASSIGNMENT = re.compile(
    r"""(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?key|auth[_-]?token|client[_-]?secret)\b
        \s*[:=]\s*["']([^"'\s]{8,})["']""",
    re.VERBOSE,
)

_PLACEHOLDERS = {
    "changeme",
    "change_me",
    "example",
    "example_key",
    "placeholder",
    "dummy",
    "password",
    "secret",
    "your_api_key",
    "your-api-key",
    "xxxxxxxx",
    "****",
}


def scan_secrets(text: str) -> list[str]:
    findings: list[str] = []
    for name, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            findings.append(name)
    for match in _GENERIC_ASSIGNMENT.finditer(text):
        value = match.group(1).strip().lower()
        if value in _PLACEHOLDERS or value.startswith(("your_", "your-", "<", "example")):
            continue
        if value.isdigit() or set(value) <= {"x", "*", "."}:
            continue
        findings.append("generic_secret_assignment")
        break
    return sorted(set(findings))


def is_probably_binary(data: bytes) -> bool:
    sample = data[:8192]
    if b"\x00" in sample:
        return True
    control = sum(
        1
        for byte in sample
        if byte < 9 or (13 < byte < 32)
    )
    return bool(sample) and control / len(sample) > 0.15


_GENERATED_MARKERS = (
    "do not edit",
    "do not modify",
    "auto-generated",
    "autogenerated",
    "automatically generated",
    "generated by",
    "@generated",
    "<auto-generated",
    "this file was generated",
    "this is a generated file",
)


def is_generated_code(text: str) -> bool:
    head = text[:2500].lower()
    return any(marker in head for marker in _GENERATED_MARKERS)


def is_minified(text: str, *, filename: str, max_line_length: int) -> bool:
    lowered = filename.lower()
    if lowered.endswith((".min.js", ".min.css", ".bundle.js", ".chunk.js")):
        return True
    lines = text.splitlines() or [text]
    if max(len(line) for line in lines) > max_line_length and len(lines) <= 5:
        return True
    if len(text) > 2000:
        average = len(text) / len(lines)
        if average > max_line_length / 2 and len(lines) < 10:
            return True
    return False


def is_sensitive_filename(filename: str, processing) -> bool:
    lowered = filename.lower()
    if lowered in {name.lower() for name in processing.sensitive_filenames}:
        return True
    if lowered.startswith(".env.") and lowered not in {".env.example", ".env.sample", ".env.template"}:
        return True
    return any(lowered.endswith(suffix) for suffix in processing.sensitive_suffixes)


def redact_path_for_log(path: str) -> str:
    return path.replace("\\", "/")[:500]