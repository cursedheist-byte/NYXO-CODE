"""Repository intelligence: classify, filter, scan, chunk, and extract samples."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..config import Settings
from .security import (
    is_generated_code,
    is_minified,
    is_probably_binary,
    is_sensitive_filename,
    scan_secrets,
)
from .similarity import band_hashes, minhash_signature, similarity_of_texts

LANGUAGE_MAP = {
    ".py": "python",
    ".pyi": "python",
    ".pyx": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".cs": "csharp",
    ".go": "go",
    ".rs": "rust",
    ".php": "php",
    ".rb": "ruby",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".swift": "swift",
    ".scala": "scala",
    ".lua": "lua",
    ".r": "r",
    ".m": "objective-c",
    ".dart": "dart",
    ".vue": "vue",
    ".svelte": "svelte",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "css",
    ".sass": "css",
    ".less": "css",
    ".sql": "sql",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".fish": "shell",
    ".ps1": "powershell",
    ".bat": "batch",
    ".cmd": "batch",
    ".json": "json",
    ".jsonc": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".ini": "config",
    ".cfg": "config",
    ".conf": "config",
    ".properties": "config",
    ".md": "markdown",
    ".markdown": "markdown",
    ".rst": "restructuredtext",
    ".adoc": "asciidoc",
    ".txt": "text",
    ".proto": "protobuf",
    ".graphql": "graphql",
    ".gql": "graphql",
    ".tf": "terraform",
    ".gradle": "groovy",
    ".groovy": "groovy",
    ".ex": "elixir",
    ".exs": "elixir",
    ".erl": "erlang",
    ".hrl": "erlang",
    ".hs": "haskell",
    ".ml": "ocaml",
    ".clj": "clojure",
    ".fs": "fsharp",
    ".vb": "visual-basic",
    ".asm": "assembly",
    ".s": "assembly",
}

CODE_LANGUAGES = {
    "python",
    "javascript",
    "typescript",
    "java",
    "c",
    "cpp",
    "csharp",
    "go",
    "rust",
    "php",
    "ruby",
    "kotlin",
    "swift",
    "scala",
    "lua",
    "r",
    "objective-c",
    "dart",
    "vue",
    "svelte",
    "html",
    "css",
    "sql",
    "shell",
    "powershell",
    "batch",
    "protobuf",
    "graphql",
    "terraform",
    "groovy",
    "elixir",
    "erlang",
    "haskell",
    "ocaml",
    "clojure",
    "fsharp",
    "visual-basic",
    "assembly",
}

MANIFEST_NAMES = {
    "package.json",
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "pipfile",
    "cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "composer.json",
    "gemfile",
    "mix.exs",
    "pubspec.yaml",
    "environment.yml",
    "environment.yaml",
    "conda.yaml",
    "deno.json",
    "tsconfig.json",
    "jsconfig.json",
    "babel.config.js",
    "vite.config.ts",
    "vite.config.js",
    "webpack.config.js",
    "rollup.config.js",
    ".gitignore",
    ".dockerignore",
    "manifest.in",
}

BUILD_NAMES = {
    "dockerfile",
    "makefile",
    "cmakelists.txt",
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "compose.yaml",
    "build.bazel",
    "workspace",
    "jenkinsfile",
    "procfile",
    "vercel.json",
    "netlify.toml",
}

EXCLUDED_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
    "composer.lock",
    "cargo.lock",
    "go.sum",
    "gemfile.lock",
    "mix.lock",
    "flake.lock",
}

TEST_DIRECTORY_NAMES = {
    "test",
    "tests",
    "__tests__",
    "spec",
    "specs",
    "testing",
    "e2e",
    "integration_tests",
}
DOCUMENTATION_DIRECTORY_NAMES = {"docs", "doc", "documentation", "wiki", "guides"}
DOCUMENTATION_FILENAMES = {
    "readme",
    "readme.md",
    "readme.rst",
    "changelog",
    "changelog.md",
    "changes.md",
    "contributing.md",
    "contributing.rst",
    "architecture.md",
    "design.md",
    "security.md",
    "license",
    "license.md",
    "code_of_conduct.md",
}


@dataclass
class FileOutcome:
    path: str
    language: str = "unknown"
    content_type: str = "other"
    category: str = "unclassified"
    decision: str = "rejected"
    reason: str | None = None
    size_bytes: int = 0
    sha256: str | None = None
    line_count: int = 0
    chunk_count: int = 0
    token_estimate: int = 0
    bands: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractionSummary:
    files_total: int
    files_accepted: int
    files_rejected: int
    samples: int
    tokens: int
    near_duplicates: int
    sample_path: str
    languages: dict[str, int]
    category_counts: dict[str, int]
    rejection_counts: dict[str, int]
    files_discovered: int = 0
    files_skipped_by_limit: int = 0
    storage_bytes: int = 0
    notes: str | None = None


def _suffix(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    if name.startswith(".") and name.count(".") == 1:
        return name.lower()
    return os.path.splitext(name)[1].lower()


def _is_test_path(path: str) -> bool:
    parts = [part.lower() for part in path.split("/")[:-1]]
    if any(part in TEST_DIRECTORY_NAMES for part in parts):
        return True
    name = path.rsplit("/", 1)[-1].lower()
    return (
        name.startswith("test_")
        or name.endswith(
            ("_test.py", "_test.go", "_test.rs", ".test.js", ".test.ts", ".spec.js", ".spec.ts", "test.java", "tests.cs")
        )
        or name.startswith(("test.", "spec."))
    )


def _is_documentation_path(path: str) -> bool:
    parts = [part.lower() for part in path.split("/")[:-1]]
    name = path.rsplit("/", 1)[-1].lower()
    extension = _suffix(path)
    return (
        name in DOCUMENTATION_FILENAMES
        or name.startswith("readme")
        or any(part in DOCUMENTATION_DIRECTORY_NAMES for part in parts)
        or extension in {".md", ".markdown", ".rst", ".adoc"}
    )


def classify_path(path: str, settings: Settings) -> tuple[str, str, str]:
    name = path.rsplit("/", 1)[-1].lower()
    extension = _suffix(path)
    language = LANGUAGE_MAP.get(extension, "text" if extension in {".txt", ""} else "unknown")

    if name in MANIFEST_NAMES or (name.startswith("tsconfig.") and name.endswith(".json")):
        return language, "manifest", "software_engineering"
    if (
        name in BUILD_NAMES
        or name.startswith(("dockerfile.", "makefile."))
        or path.lower().startswith(".github/workflows/")
        or "/ci/" in f"/{path.lower()}"
        or name in {".gitlab-ci.yml", "azure-pipelines.yml", "bitbucket-pipelines.yml"}
    ):
        return language, "build", "software_engineering"
    if name in {"openapi.json", "openapi.yaml", "openapi.yml", "swagger.json", "swagger.yaml", "swagger.yml"}:
        return language, "api_definition", "software_engineering"
    if extension in {".proto", ".graphql", ".gql"}:
        return language, "api_definition", "software_engineering"
    if _is_documentation_path(path):
        if not settings.processing.keep_docs:
            return language, "documentation", "excluded_documentation"
        return language, "documentation", "documentation"
    if _is_test_path(path):
        if not settings.processing.keep_tests:
            return language, "test", "excluded_test"
        return language, "test", "testing_debugging"
    if extension in {".json", ".jsonc", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".properties", ".xml"}:
        return language, "config", "software_engineering"
    if language in CODE_LANGUAGES:
        return language, "source", "code_pretraining"
    if language in {"markdown", "restructuredtext", "asciidoc", "text"}:
        return language, "documentation", "documentation"
    return language, "other", "unclassified"


def _read_text(path: Path, max_bytes: int) -> tuple[str | None, bytes | None, str | None]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        return None, None, f"unreadable:{type(exc).__name__}"
    if size == 0:
        return None, None, "empty_file"
    if size > max_bytes:
        return None, None, "too_large"
    try:
        data = path.read_bytes()
    except OSError as exc:
        return None, None, f"unreadable:{type(exc).__name__}"
    if is_probably_binary(data):
        return None, None, "binary_file"
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None, None, "invalid_utf8"
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text, data, None


def _chunk_text(
    text: str,
    *,
    max_chars: int,
    max_line_chars: int,
    min_chars: int,
) -> tuple[list[tuple[int, int, str]], str | None]:
    lines = text.split("\n")
    if any(len(line) > max_line_chars for line in lines):
        return [], "line_too_long"
    chunks: list[tuple[int, int, str]] = []
    current: list[str] = []
    current_length = 0
    start_line = 1
    for index, line in enumerate(lines, start=1):
        addition = len(line) + (1 if current else 0)
        if current and current_length + addition > max_chars:
            chunk = "\n".join(current)
            if len(chunk.strip()) >= min_chars:
                chunks.append((start_line, index - 1, chunk))
            current = []
            current_length = 0
            start_line = index
        current.append(line)
        current_length += len(line) + (1 if len(current) > 1 else 0)
    if current:
        chunk = "\n".join(current)
        if len(chunk.strip()) >= min_chars:
            chunks.append((start_line, len(lines), chunk))
    return chunks, None


def _path_is_excluded(path: str, exclude_globs: tuple[str, ...]) -> bool:
    parts = path.split("/")
    lowered_parts = [part.lower() for part in parts]
    lowered = path.lower()
    for pattern in exclude_globs:
        pattern_lower = pattern.lower()
        if any(char in pattern_lower for char in "*?/"):
            if fnmatch.fnmatch(lowered, pattern_lower):
                return True
        elif pattern_lower in lowered_parts:
            return True
    return False


def _select_paths(
    tracked_files: list[str],
    settings: Settings,
) -> tuple[list[str], list[FileOutcome], int]:
    """Apply path-level exclusions, depth, and the file cap before reading anything."""

    max_files = settings.limits.max_files_per_repository
    max_depth = settings.limits.max_directory_depth
    exclude_globs = settings.processing.exclude_globs
    exclude_suffixes = tuple(settings.processing.exclude_suffixes)
    candidates: list[str] = []
    rejected: list[FileOutcome] = []
    for path in tracked_files:
        depth = len(path.split("/")) - 1
        lowered = path.lower()
        name = path.rsplit("/", 1)[-1]
        language, content_type, category = classify_path(path, settings)
        outcome = FileOutcome(path=path, language=language, content_type=content_type, category=category)
        if depth > max_depth:
            outcome.reason = "path_too_deep"
        elif _path_is_excluded(path, exclude_globs):
            outcome.reason = "excluded_directory"
        elif any(lowered.endswith(suffix) for suffix in exclude_suffixes):
            outcome.reason = "excluded_file_type"
        elif name.lower() in EXCLUDED_FILENAMES:
            outcome.reason = "generated_lockfile"
        elif is_sensitive_filename(name, settings.processing):
            outcome.reason = "sensitive_filename"
        elif category.startswith("excluded_"):
            outcome.reason = category
        elif content_type == "other":
            outcome.reason = "unsupported_file_type"
        else:
            candidates.append(path)
            continue
        rejected.append(outcome)
    skipped = max(0, len(candidates) - max_files)
    return candidates[:max_files], rejected, skipped


def _near_duplicate_files(
    outcomes: list[FileOutcome],
    repository_path: Path,
    *,
    threshold: float,
    cancel_check: Callable[[], None] | None = None,
    max_candidates: int = 50_000,
) -> list[tuple[str, str, float]]:
    buckets: dict[str, list[str]] = defaultdict(list)
    by_path = {outcome.path: outcome for outcome in outcomes}
    for outcome in outcomes:
        for band in outcome.bands:
            buckets[band].append(outcome.path)
    candidates: set[tuple[str, str]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        for index, first in enumerate(members):
            for second in members[index + 1 :]:
                pair = (first, second) if first < second else (second, first)
                candidates.add(pair)
                if len(candidates) >= max_candidates:
                    break
            if len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break
    pairs: list[tuple[str, str, float]] = []
    connections: Counter[str] = Counter()
    for pair_index, (first, second) in enumerate(sorted(candidates)):
        if cancel_check is not None and pair_index % 50 == 0:
            cancel_check()
        if connections[first] >= 3 or connections[second] >= 3:
            continue
        if by_path[first].sha256 == by_path[second].sha256:
            continue
        try:
            first_text = (repository_path / first).read_text(encoding="utf-8", errors="replace")
            second_text = (repository_path / second).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(first_text) + len(second_text) > 400_000:
            continue
        similarity = similarity_of_texts(first_text, second_text)
        if similarity >= threshold:
            pairs.append((first, second, round(similarity, 4)))
            connections[first] += 1
            connections[second] += 1
    return pairs


def _progress(
    callback: Callable[[dict[str, Any]], None] | None,
    *,
    stage: str,
    done: int,
    total: int,
    accepted: int,
    rejected: int,
    samples: int,
    tokens: int,
) -> None:
    if callback is None:
        return
    callback(
        {
            "stage": stage,
            "files_done": done,
            "files_total": total,
            "files_accepted": accepted,
            "files_rejected": rejected,
            "samples": samples,
            "tokens": tokens,
        }
    )


def extract_repository_content(
    *,
    repository_path: Path,
    repository_id: str,
    repository_url: str,
    commit_hash: str,
    license_spdx: str | None,
    license_name: str | None,
    settings: Settings,
    tracked_files: list[str],
    sample_path: Path,
    cancel_check: Callable[[], None] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    max_storage_bytes: int | None = None,
) -> tuple[ExtractionSummary, list[FileOutcome]]:
    processing = settings.processing
    max_bytes = settings.limits.max_file_kb * 1024
    max_files = settings.limits.max_files_per_repository
    max_samples = settings.limits.max_total_samples
    min_chars = max(processing.min_file_bytes // 2, 20)
    outcomes: list[FileOutcome] = []
    rejections: Counter[str] = Counter()
    seen_hashes: dict[str, str] = {}
    accepted_text_candidates: list[FileOutcome] = []

    selected, pre_rejected, skipped_by_limit = _select_paths(tracked_files, settings)
    outcomes.extend(pre_rejected)
    for outcome in pre_rejected:
        rejections[outcome.reason or "filtered"] += 1

    total = max(len(tracked_files), 1)
    accepted_running = 0
    rejected_running = len(pre_rejected)
    _progress(
        progress,
        stage="scanning",
        done=0,
        total=total,
        accepted=0,
        rejected=rejected_running,
        samples=0,
        tokens=0,
    )

    for index, path in enumerate(selected):
        if cancel_check is not None and index % 25 == 0:
            cancel_check()
        if index % 100 == 0:
            _progress(
                progress,
                stage="scanning",
                done=index + len(pre_rejected),
                total=total,
                accepted=accepted_running,
                rejected=rejected_running,
                samples=0,
                tokens=0,
            )
        name = path.rsplit("/", 1)[-1]
        language, content_type, category = classify_path(path, settings)
        outcome = FileOutcome(path=path, language=language, content_type=content_type, category=category)
        text, data, error = _read_text(repository_path / path, max_bytes)
        if error is not None or text is None or data is None:
            outcome.reason = error or "unreadable"
            rejections[outcome.reason] += 1
            rejected_running += 1
            outcomes.append(outcome)
            continue
        outcome.size_bytes = len(data)
        outcome.sha256 = hashlib.sha256(data).hexdigest()
        outcome.line_count = text.count("\n") + 1
        secrets_found = scan_secrets(text)
        if len(text.strip()) < processing.min_file_bytes:
            outcome.reason = "too_small"
        elif is_minified(text, filename=name, max_line_length=processing.minified_line_length):
            outcome.reason = "minified_code"
        elif is_generated_code(text):
            outcome.reason = "generated_code"
        elif secrets_found:
            outcome.reason = "secret_detected:" + ",".join(secrets_found)
        elif outcome.sha256 in seen_hashes:
            outcome.reason = f"exact_duplicate_of:{seen_hashes[outcome.sha256]}"
        if outcome.reason is not None:
            key = "secret_detected" if outcome.reason.startswith("secret_detected") else outcome.reason
            if key.startswith("exact_duplicate_of"):
                key = "exact_duplicate"
            rejections[key] += 1
            rejected_running += 1
            outcomes.append(outcome)
            continue
        seen_hashes[outcome.sha256] = path
        outcome.bands = tuple(band_hashes(minhash_signature(text)))
        outcome.decision = "accepted"
        accepted_running += 1
        outcomes.append(outcome)
        accepted_text_candidates.append(outcome)

    if cancel_check is not None:
        cancel_check()
    _progress(
        progress,
        stage="deduplicating",
        done=total,
        total=total,
        accepted=accepted_running,
        rejected=rejected_running,
        samples=0,
        tokens=0,
    )

    near_pairs = _near_duplicate_files(
        accepted_text_candidates,
        repository_path,
        threshold=processing.near_duplicate_threshold,
        cancel_check=cancel_check,
    )
    by_path = {outcome.path: outcome for outcome in accepted_text_candidates}
    near_rejected: dict[str, str] = {}
    for first, second, _similarity in near_pairs:
        first_outcome = by_path[first]
        second_outcome = by_path[second]
        if first_outcome.decision != "accepted" or second_outcome.decision != "accepted":
            continue
        keeper, duplicate = sorted((first, second))
        duplicate_outcome = by_path[duplicate]
        duplicate_outcome.decision = "rejected"
        duplicate_outcome.reason = f"near_duplicate_of:{keeper}"
        duplicate_outcome.bands = ()
        near_rejected[duplicate] = keeper
        rejections["near_duplicate"] += 1
        accepted_running -= 1
        rejected_running += 1

    _progress(
        progress,
        stage="writing_samples",
        done=total,
        total=total,
        accepted=accepted_running,
        rejected=rejected_running,
        samples=0,
        tokens=0,
    )

    sample_count = 0
    token_total = 0
    sample_bytes = 0
    category_counts: Counter[str] = Counter()
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    notes: list[str] = []
    if skipped_by_limit:
        notes.append(
            f"File limit reached: processed {max_files} of {len(selected) + skipped_by_limit} eligible files "
            f"(max_files_per_repository={max_files}); {skipped_by_limit} eligible files were not inspected."
        )
    storage_limited = False
    sample_limited = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=sample_path.parent, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            for outcome_index, outcome in enumerate(outcomes):
                if outcome.decision != "accepted":
                    continue
                if cancel_check is not None and outcome_index % 25 == 0:
                    cancel_check()
                if sample_count >= max_samples:
                    sample_limited = True
                    notes.append(
                        f"Sample limit reached: stopped at {max_samples} samples "
                        f"(max_total_samples={max_samples})."
                    )
                    break
                text, _data, error = _read_text(repository_path / outcome.path, max_bytes)
                if text is None or error is not None:
                    outcome.decision = "rejected"
                    outcome.reason = error or "unreadable"
                    rejections[outcome.reason] += 1
                    continue
                chunks, chunk_error = _chunk_text(
                    text,
                    max_chars=settings.limits.max_sample_chars,
                    max_line_chars=processing.max_line_chars,
                    min_chars=min_chars,
                )
                if chunk_error is not None or not chunks:
                    outcome.decision = "rejected"
                    outcome.reason = chunk_error or "no_usable_content"
                    rejections[outcome.reason] += 1
                    continue
                path_digest = hashlib.blake2b(outcome.path.encode("utf-8"), digest_size=8).hexdigest()
                for chunk_index, (start_line, end_line, chunk) in enumerate(chunks):
                    if cancel_check is not None:
                        cancel_check()
                    if sample_count >= max_samples:
                        sample_limited = True
                        notes.append(
                            f"Sample limit reached: stopped at {max_samples} samples "
                            f"(max_total_samples={max_samples})."
                        )
                        break
                    sample_id = f"{repository_id}:{path_digest}:{chunk_index:03d}"
                    token_estimate = max(1, len(chunk) // 4)
                    chunk_bands = band_hashes(minhash_signature(chunk))
                    metadata = {
                        "repository_id": repository_id,
                        "repository_url": repository_url,
                        "commit": commit_hash,
                        "path": outcome.path,
                        "source_url": f"{repository_url.rstrip('/')}/blob/{commit_hash}/{outcome.path}",
                        "start_line": start_line,
                        "end_line": end_line,
                        "chunk_index": chunk_index,
                        "chunk_total": len(chunks),
                        "language": "en-or-code-or-hinglish",
                        "programming_language": outcome.language,
                        "content_type": outcome.content_type,
                        "category": outcome.category,
                        "task_category": outcome.category,
                        "license_spdx": license_spdx,
                        "license_name": license_name,
                        "char_count": len(chunk),
                        "line_count": end_line - start_line + 1,
                        "minhash_bands": list(chunk_bands),
                        "file_minhash_bands": list(outcome.bands),
                        "ingestion_version": "studio-ingest-1.1",
                    }
                    line = (
                        json.dumps(
                            {"id": sample_id, "source_id": repository_id, "text": chunk, "metadata": metadata},
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    encoded_length = len(line.encode("utf-8"))
                    if max_storage_bytes is not None and sample_bytes + encoded_length > max_storage_bytes:
                        storage_limited = True
                        notes.append(
                            "Processing storage limit reached: stopped writing samples at "
                            f"{max_storage_bytes // (1024 * 1024)} MB (max_processing_storage_mb)."
                        )
                        break
                    handle.write(line)
                    sample_bytes += encoded_length
                    sample_count += 1
                    token_total += token_estimate
                    category_counts[outcome.category] += 1
                if storage_limited or sample_limited:
                    break
                outcome.chunk_count = len(chunks)
                outcome.token_estimate = sum(max(1, len(chunk) // 4) for _, _, chunk in chunks)
                if outcome.token_estimate == 0:
                    outcome.decision = "rejected"
                    outcome.reason = "no_usable_content"
                if outcome_index % 100 == 0:
                    _progress(
                        progress,
                        stage="writing_samples",
                        done=total,
                        total=total,
                        accepted=accepted_running,
                        rejected=rejected_running,
                        samples=sample_count,
                        tokens=token_total,
                    )
        os.replace(temporary_path, sample_path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    accepted = sum(1 for outcome in outcomes if outcome.decision == "accepted")
    for outcome in outcomes:
        if outcome.decision != "accepted" and outcome.reason is None:
            outcome.reason = "filtered"
    languages = Counter(
        outcome.language for outcome in outcomes if outcome.decision == "accepted"
    )
    return ExtractionSummary(
        files_total=len(tracked_files),
        files_accepted=accepted,
        files_rejected=len(outcomes) - accepted,
        samples=sample_count,
        tokens=token_total,
        near_duplicates=len(near_rejected),
        sample_path=str(sample_path),
        languages=dict(languages),
        category_counts=dict(category_counts),
        rejection_counts=dict(rejections),
        files_discovered=len(tracked_files),
        files_skipped_by_limit=skipped_by_limit,
        storage_bytes=sample_bytes,
        notes=" ".join(dict.fromkeys(notes)) or None,
    ), outcomes
