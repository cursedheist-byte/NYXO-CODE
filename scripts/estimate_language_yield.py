"""Measure the real token yield of the approved repositories.

The corpus's language shares put PowerShell at 0.022 % of all tokens and C at
0.52 %, both below the ~1 % floor a language needs at 2-3B scale. Before any
of this is imported, the yield has to be **measured**: how much PowerShell,
C, C#, PHP, SQL, CSS and C text the approved repositories actually contain.

Two measurements are combined:

* the **bytes** of each file extension in each repository, from the GitHub
  trees API. The API reports a blob's size, so the total is exact and no
  repository is cloned.
* the **characters per token** of that language under the project's own v1
  tokenizer, measured on the files that are already on disk.

One trees call returns the whole file tree, so it is bucketed by extension
and reported for **every** language at once. That matters because the GitHub
``language:`` filter names a repository's *primary* language, not the
languages it contains: ``PowerShell/PowerShell`` is a C# repository that also
carries the PowerShell engine's own scripts, and a repository discovered as
C# would otherwise never have its ``.ps1`` content counted.

The result is an estimate of the tokens each repository would add. It is
labelled as an estimate: it counts bytes, not tokens, and it does not model
the corpus builder's filters.

Usage::

    .venv/Scripts/python.exe scripts/estimate_language_yield.py --languages PowerShell C#
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCREENING = ROOT / "studio" / "workspace" / "license_screen" / "screening.json"
CANDIDATES = ROOT / "configs" / "data" / "repository_candidates.json"
REPOS = ROOT / "studio" / "workspace" / "repos"

#: The file extensions that count as each language. The corpus builder works
#: from tree-sitter definitions, so these are the extensions it would
#: actually extract code units from.
LANGUAGE_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "PowerShell": (".ps1", ".psm1", ".psd1"),
    "C#": (".cs",),
    "PHP": (".php",),
    "SQL": (".sql",),
    "CSS": (".css",),
    "C": (".c", ".h"),
    "Java": (".java",),
    "JavaScript": (".js", ".jsx", ".mjs", ".cjs"),
    "TypeScript": (".ts", ".tsx"),
    "Go": (".go",),
    "Rust": (".rs",),
    "Bash": (".sh", ".bash"),
    "HTML": (".html", ".htm"),
    "Python": (".py",),
    "CPP": (".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx"),
}

#: Directories that hold third-party code rather than the repository's own
#: code. The corpus builder excludes them, so they are excluded here too.
SKIP_DIRECTORIES = {
    ".git", "node_modules", "vendor", "deps", "extern", "vcpkg", "third_party",
    "thirdparty", "dist", "build", "out", "target", ".venv", "venv",
}

#: How many files of one extension are tokenised. The characters-per-token
#: ratio is a property of the language, not of the individual file, so a
#: bounded sample is enough.
MAX_FILES_PER_EXTENSION = 150

#: Repositories whose average target file is larger than this are data blobs
#: rather than code.
MAX_AVERAGE_FILE_BYTES = 120_000

API = "https://api.github.com/repos"


def api_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "nyxo-code-corpus-builder",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def tree_bytes(owner_repo: str, branch: str) -> dict:
    """Bytes per file extension in a repository's tree, from one API call."""

    url = f"{API}/{owner_repo}/git/trees/{branch}?recursive=1"
    try:
        payload = api_json(url)
    except urllib.error.HTTPError as error:
        return {"error": f"http {error.code}"}
    except Exception as error:  # pragma: no cover - network diagnostics only
        return {"error": str(error)}

    bytes_by_extension: dict[str, int] = defaultdict(int)
    files_by_extension: dict[str, int] = defaultdict(int)
    for entry in payload.get("tree", []):
        if entry.get("type") != "blob":
            continue
        path = entry.get("path", "")
        extension = Path(path).suffix.lower()
        if not extension:
            continue
        bytes_by_extension[extension] += int(entry.get("size") or 0)
        files_by_extension[extension] += 1
    return {
        "bytes_by_extension": dict(bytes_by_extension),
        "files_by_extension": dict(files_by_extension),
        "truncated": bool(payload.get("truncated")),
    }


def local_chars_per_token(tokenizer_dir: Path, languages: list[str]) -> dict[str, float]:
    """Characters per token, measured on the files already on disk."""

    from src.tokenizer import NyxoTokenizer

    tokenizer = NyxoTokenizer.from_pretrained(tokenizer_dir)
    wanted = {
        extension
        for language, extensions in LANGUAGE_EXTENSIONS.items()
        if language in languages
        for extension in extensions
    }
    samples: dict[str, list[str]] = defaultdict(list)

    for root, directories, files in os.walk(REPOS):
        # Prune in place: this is what makes the walk affordable.
        directories[:] = [
            name for name in directories if name.lower() not in SKIP_DIRECTORIES
        ]
        for name in files:
            extension = Path(name).suffix.lower()
            if extension not in wanted:
                continue
            if len(samples[extension]) >= MAX_FILES_PER_EXTENSION:
                continue
            path = Path(root) / name
            try:
                if path.stat().st_size > 400_000:
                    continue
                samples[extension].append(
                    path.read_text(encoding="utf-8", errors="ignore")
                )
            except OSError:
                continue

    result: dict[str, float] = {}
    for language, extensions in LANGUAGE_EXTENSIONS.items():
        if language not in languages:
            continue
        characters = 0
        tokens = 0
        files = 0
        for extension in extensions:
            for text in samples.get(extension, []):
                characters += len(text)
                tokens += len(tokenizer.encode(text))
                files += 1
        if characters and tokens:
            result[language] = round(characters / tokens, 4)
            print(
                f"  measured {language}: {files} files, {characters:,} chars, "
                f"{tokens:,} tokens -> {result[language]} chars/token",
                flush=True,
            )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="+", default=["PowerShell", "C#", "C"])
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "configs" / "tokenizer" / "phase8_byte_level_bpe_32k_v1",
    )
    parser.add_argument("--max-repos", type=int, default=250)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--only-language",
        action="store_true",
        help="only measure repositories discovered under one of --languages",
    )
    args = parser.parse_args()

    register = json.loads(SCREENING.read_text(encoding="utf-8"))
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    info = {item["url"].rstrip("/").lower(): item for item in candidates.get("discovered", [])}

    approved = [row for row in register["results"] if row.get("status") == "approved"]
    if args.only_language:
        approved = [
            row
            for row in approved
            if info.get(row["url"].rstrip("/").lower(), {}).get("language")
            in args.languages
        ]
    print(f"approved repositories to measure: {len(approved)}", flush=True)

    chars_per_token = local_chars_per_token(args.tokenizer, args.languages)
    print("chars per token:", json.dumps(chars_per_token), flush=True)

    rows = []
    for index, row in enumerate(approved[: args.max_repos], start=1):
        url = row["url"].rstrip("/").removesuffix(".git")
        owner_repo = url.removeprefix("https://github.com/")
        candidate = info.get(row["url"].rstrip("/").lower(), {})
        measured = tree_bytes(owner_repo, row.get("branch") or "main")
        if "error" in measured:
            print(f"[{index}/{len(approved)}] {owner_repo}: {measured['error']}", flush=True)
            if measured["error"].endswith("403"):
                print("  rate allowance exhausted, stopping", flush=True)
                break
            continue
        repo_mb = candidate.get("api_size_kb", 0) / 1024
        entry = {
            "repo": owner_repo,
            "spdx": row.get("spdx"),
            "discovered_as": candidate.get("language"),
            "repo_mb": round(repo_mb, 1),
            "truncated_tree": measured["truncated"],
            "languages": {},
        }
        summary = []
        for language, extensions in LANGUAGE_EXTENSIONS.items():
            if language not in args.languages:
                continue
            total = sum(measured["bytes_by_extension"].get(ext, 0) for ext in extensions)
            count = sum(measured["files_by_extension"].get(ext, 0) for ext in extensions)
            if not total:
                continue
            ratio = chars_per_token.get(language)
            tokens = int(total / ratio) if ratio else None
            average = total / max(count, 1)
            entry["languages"][language] = {
                "files": count,
                "bytes": total,
                "chars_per_token": ratio,
                "estimated_tokens": tokens,
                "average_file_bytes": round(average),
                "blob_like": average > MAX_AVERAGE_FILE_BYTES,
            }
            summary.append(f"{language}: {count} files {total / 1e6:.1f}MB ~{tokens:,}tok")
        rows.append(entry)
        print(
            f"[{index}/{len(approved)}] {owner_repo} ({repo_mb:.0f}MB repo): "
            + ("; ".join(summary) if summary else "no target-language files"),
            flush=True,
        )
        time.sleep(1.0)

    totals: dict[str, dict] = defaultdict(
        lambda: {"repositories": 0, "files": 0, "bytes": 0, "estimated_tokens": 0}
    )
    for row in rows:
        for language, data in row["languages"].items():
            bucket = totals[language]
            bucket["repositories"] += 1
            bucket["files"] += data["files"]
            bucket["bytes"] += data["bytes"]
            bucket["estimated_tokens"] += data["estimated_tokens"] or 0

    report = {
        "languages": args.languages,
        "tokenizer": str(args.tokenizer),
        "chars_per_token": chars_per_token,
        "totals": {k: dict(v) for k, v in totals.items()},
        "repositories": rows,
    }
    if args.output:
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"written {args.output}")
    print(json.dumps({k: dict(v) for k, v in totals.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
