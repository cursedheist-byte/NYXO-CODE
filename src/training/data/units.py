"""Language-aware source unit extraction with tree-sitter.

The Phase-7 corpus pipeline could only extract units from Python, and from
JavaScript/TypeScript through the TypeScript compiler API. That is why the
training corpus ended up 99.8 % Python even though 7.5 GB of
multi-language source was already on disk.

This module extracts **definition units** — functions, classes, methods and
equivalent constructs — from any language that ``tree_sitter_language_pack``
can parse. The unit boundary is the definition, not the file, which is what
makes the resulting records useful for training: each unit is a
self-contained, semantically complete piece of code with its own
documentation context.

Design notes:

* **Outermost-first traversal.** A method inside a class is not emitted
  separately from its class, which avoids near-duplicate records that differ
  only by indentation.
* **Extension-driven language selection.** The parser is chosen from the
  file extension, so a repository can contain several languages at once.
* **Byte-level syntax validation.** A unit is only kept when the file
  parses without error nodes, which removes the bulk of the malformed and
  machine-generated noise from real repositories.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

try:  # pragma: no cover - import guard for environments without the package
    from tree_sitter_language_pack import get_parser
except ImportError:  # pragma: no cover
    get_parser = None  # type: ignore[assignment]


EXTENSION_LANGUAGES: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".java": "java",
    ".cs": "csharp",
    ".rs": "rust",
    ".go": "go",
    ".php": "php",
    ".bash": "bash",
    ".sh": "bash",
    ".zsh": "bash",
    ".ps1": "powershell",
    ".psm1": "powershell",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".sql": "sql",
}

# Definition node types per language. The outermost matching node wins.
UNIT_NODE_TYPES: dict[str, frozenset[str]] = {
    "python": frozenset({"function_definition", "class_definition"}),
    "javascript": frozenset({"function_declaration", "class_declaration", "method_definition"}),
    "typescript": frozenset(
        {"function_declaration", "class_declaration", "method_definition", "interface_declaration"}
    ),
    "c": frozenset({"function_definition", "struct_specifier", "enum_specifier"}),
    "cpp": frozenset(
        {
            "function_definition",
            "class_specifier",
            "struct_specifier",
            "namespace_definition",
            "template_declaration",
        }
    ),
    "java": frozenset({"class_declaration", "interface_declaration", "enum_declaration"}),
    "csharp": frozenset({"class_declaration", "interface_declaration", "struct_declaration", "record_declaration"}),
    "rust": frozenset({"function_item", "struct_item", "enum_item", "impl_item", "trait_item"}),
    "go": frozenset({"function_declaration", "method_declaration", "type_declaration"}),
    "php": frozenset({"function_definition", "class_declaration", "method_declaration", "interface_declaration"}),
    "bash": frozenset({"function_definition"}),
    "powershell": frozenset({"function_statement"}),
    # HTML, CSS and SQL have no definition construct; whole-file records are
    # produced for them by the caller instead.
    "html": frozenset(),
    "css": frozenset(),
    "sql": frozenset(),
}

# Languages whose units are whole files rather than definition nodes.
FILE_LEVEL_LANGUAGES = frozenset({"html", "css", "sql"})

EXCLUDED_SEGMENTS = frozenset(
    {
        "node_modules",
        "dist",
        "build",
        "target",
        "vendor",
        "site-packages",
        ".venv",
        "venv",
        "__pycache__",
        ".git",
        ".next",
        ".nuxt",
        "coverage",
        "fixtures",
        "testdata",
        "generated",
        "third_party",
        "thirdparty",
        "external",
        "examples",
        "example",
        "docs",
        "doc",
        "benchmarks",
        "benchmark",
        # Vendored dependency trees. ``nodejs/node`` alone ships ~50k files
        # under ``deps/`` (V8, undici, zlib); they are upstream copies, not
        # the repository's own code.
        "deps",
        "extern",
        "vcpkg",
    }
)

EXCLUDED_FILENAME_MARKERS = (
    ".d.ts",
    ".min.js",
    ".min.css",
    ".map",
    ".snap",
    ".pyc",
    "_pb2.py",
    ".generated.",
    ".g.dart",
    ".pb.go",
)

MAX_FILE_BYTES = 512 * 1024
MAX_UNIT_CHARS = 20_000
MIN_UNIT_CHARS = 40
MINIFIED_LINE_CHARS = 500


@dataclass
class SourceUnit:
    """One extracted definition."""

    language: str
    unit_kind: str
    unit_name: str
    text: str
    path: str
    start_line: int
    end_line: int


def language_for_path(path: Path) -> str | None:
    """Return the language for a path, or ``None`` when it is not supported."""

    name = path.name.lower()
    if any(marker in name for marker in EXCLUDED_FILENAME_MARKERS):
        return None
    suffix = path.suffix.lower()
    return EXTENSION_LANGUAGES.get(suffix)


def is_excluded_path(path: Path) -> bool:
    """Return ``True`` when any path segment is an excluded build/vendor directory."""

    return any(part in EXCLUDED_SEGMENTS for part in path.parts)


def looks_minified(text: str) -> bool:
    """Detect minified or generated blobs by their line length."""

    for line in text.splitlines()[:20]:
        if len(line) > MINIFIED_LINE_CHARS:
            return True
    return False


def _has_error(node) -> bool:
    """Return ``True`` when the subtree contains a syntax error.

    ``has_error`` is evaluated natively by tree-sitter, so this is a C-level
    check. An earlier Python-level recursive walk over every node was the
    dominant cost of the whole extraction pass.
    """

    return bool(node.has_error)


def _node_name(node) -> str:
    for child in node.children:
        if child.type in {"identifier", "type_identifier", "property_identifier", "name"}:
            return child.text.decode("utf-8", errors="replace")
    return ""


def _collect(node, wanted: frozenset[str], out: list) -> None:
    """Collect the outermost nodes whose type is in ``wanted``."""

    if node.type in wanted:
        out.append(node)
        return
    for child in node.children:
        _collect(child, wanted, out)


def extract_units(
    path: Path,
    source: bytes,
    language: str,
) -> list[SourceUnit]:
    """Extract definition units from one file.

    Returns an empty list when the file does not parse cleanly, when the
    language has no definition construct, or when the content is excluded.
    """

    if get_parser is None:
        return []
    if language in FILE_LEVEL_LANGUAGES:
        text = source.decode("utf-8", errors="replace")
        if len(text.strip()) < MIN_UNIT_CHARS:
            return []
        return [
            SourceUnit(
                language=language,
                unit_kind="file",
                unit_name=path.name,
                text=text,
                path=str(path),
                start_line=1,
                end_line=text.count("\n") + 1,
            )
        ]

    wanted = UNIT_NODE_TYPES.get(language)
    if not wanted:
        return []

    try:
        parser = get_parser(language)
    except Exception:
        return []
    tree = parser.parse(source)
    if _has_error(tree.root_node):
        return []

    matches: list = []
    _collect(tree.root_node, wanted, matches)

    units: list[SourceUnit] = []
    for node in matches:
        text = node.text.decode("utf-8", errors="replace")
        if len(text) < MIN_UNIT_CHARS or len(text) > MAX_UNIT_CHARS:
            continue
        if looks_minified(text):
            continue
        # A unit that contains a syntax error is not valid code and must not
        # become a training target.
        if _has_error(node):
            continue
        units.append(
            SourceUnit(
                language=language,
                unit_kind=node.type,
                unit_name=_node_name(node),
                text=text,
                path=str(path),
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
            )
        )
    return units


def iter_repository_files(root: Path, limit: int | None = None) -> Iterator[Path]:
    """Yield candidate source files under ``root``.

    Uses ``os.walk`` with in-place directory pruning rather than
    ``Path.rglob``: the excluded build/vendor directories hold the large
    majority of the files in a modern repository, and pruning them before
    they are enumerated is the difference between minutes and hours.
    """

    import os

    count = 0
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        dirnames[:] = [
            name
            for name in dirnames
            if name not in EXCLUDED_SEGMENTS and not name.startswith(".") and name != "__pycache__"
        ]
        for filename in filenames:
            path = Path(dirpath) / filename
            if language_for_path(path) is None:
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            yield path
            count += 1
            if limit is not None and count >= limit:
                return
