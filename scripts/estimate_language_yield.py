"""Estimate the token yield of the thin-language candidate repositories.

The corpus-v2 language-share measurement put PowerShell at 0.022 % of all
tokens - 42,000 tokens in the whole corpus, about 92,000 seen per epoch. A
declared priority language that thin cannot be learned, so the corpus needs
more of it. Before anything is imported, the yield has to be **measured**:
how much PowerShell, C#, PHP, SQL, CSS and C text the approved candidates
actually contain.

Two measurements are combined:

* the **bytes** of each file extension in each repository, from the GitHub
  trees API. The API reports a blob's size, so the total is exact and no
  repository is cloned.
* the **characters per token** of that language under the project's own v1
  tokenizer, measured on the files that are already on disk. A byte count
  alone does not say how many tokens it is worth.

The result is an estimate of the tokens each repository would add, which is
what the mixture decision needs. It is an estimate and it is labelled as one:
it counts bytes, not tokens, and it does not model the corpus builder's
filters.

Usage::

    .venv/Scripts/python.exe scripts/estimate_language_yield.py --languages PowerShell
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
#: from tree-sitter definitions, so these are the extensions a builder would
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
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.loads(response.read().decode("utf-8"))


def tree_bytes(owner_repo: str, branch: str, extensions: tuple[str, ...]) -> dict:
    """Total bytes of the given extensions in a repository's file tree."""

    url = f"{API}/{owner_repo}/git/trees/{branch}?recursive=1"
    try:
        payload = api_json(url)
    except urllib.error.HTTPError as error:
        return {"error": f"http {error.code}"}
    except Exception as error:  # pragma: no cover - network diagnostics only
        return {"error": str(error)}

    total = 0
    files = 0
    for entry in payload.get("tree", []):
        if entry.get("type") != "blob":
            continue
        name = entry.get("path", "")
        if name.lower().endswith(extensions):
            total += int(entry.get("size") or 0)
            files += 1
    return {
        "bytes": total,
        "files": files,
        "truncated": bool(payload.get("truncated")),
    }


#: Directories that hold third-party code rather than the repository's own
#: code. The corpus builder excludes them, so they are excluded here too.
SKIP_DIRECTORIES = {
    ".git", "node_modules", "vendor", "deps", "extern", "vcpkg", "third_party",
    "thirdparty", "dist", "build", "out", "target", ".venv", "venv",
}

#: How many files of one extension are tokenised. The characters-per-token
#: ratio is a property of the language, not of the individual file, so a
#: bounded sample is enough - and tokenising every file in 46,325
#: directories is not affordable.
MAX_FILES_PER_EXTENSION = 150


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
    parser.add_argument("--languages", nargs="+", default=["PowerShell"])
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "configs" / "tokenizer" / "phase8_byte_level_bpe_32k_v1",
    )
    parser.add_argument("--max-repos", type=int, default=60)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    register = json.loads(SCREENING.read_text(encoding="utf-8"))
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    language_of = {
        item["url"].rstrip("/").lower(): item.get("language")
        for item in candidates.get("discovered", [])
    }

    approved = [
        row
        for row in register["results"]
        if row.get("status") == "approved"
        and language_of.get(row["url"].rstrip("/").lower()) in args.languages
    ]
    print(f"approved candidates in {args.languages}: {len(approved)}")

    chars_per_token = local_chars_per_token(args.tokenizer, args.languages)
    print("measured characters per token:", json.dumps(chars_per_token))

    rows = []
    for index, row in enumerate(approved[: args.max_repos], start=1):
        url = row["url"].rstrip("/").removesuffix(".git")
        owner_repo = url.removeprefix("https://github.com/")
        language = language_of[row["url"].rstrip("/").lower()]
        extensions = LANGUAGE_EXTENSIONS[language]
        measured = tree_bytes(owner_repo, row.get("branch") or "main", extensions)
        if "error" in measured:
            print(f"[{index}/{len(approved)}] {owner_repo}: {measured['error']}", flush=True)
            continue
        ratio = chars_per_token.get(language)
        tokens = int(measured["bytes"] / ratio) if ratio else None
        rows.append(
            {
                "repo": owner_repo,
                "language": language,
                "spdx": row.get("spdx"),
                "files": measured["files"],
                "bytes": measured["bytes"],
                "chars_per_token": ratio,
                "estimated_tokens": tokens,
                "truncated_tree": measured["truncated"],
            }
        )
        print(
            f"[{index}/{len(approved)}] {owner_repo} ({language}): "
            f"{measured['files']} files, {measured['bytes'] / 1e6:.2f} MB, "
            f"~{tokens:,} tokens" + (" [tree truncated]" if measured["truncated"] else ""),
            flush=True,
        )
        time.sleep(1.0)

    totals: dict[str, dict] = defaultdict(lambda: {"files": 0, "bytes": 0, "estimated_tokens": 0})
    for row in rows:
        bucket = totals[row["language"]]
        bucket["files"] += row["files"]
        bucket["bytes"] += row["bytes"]
        bucket["estimated_tokens"] += row["estimated_tokens"] or 0

    report = {
        "languages": args.languages,
        "tokenizer": str(args.tokenizer),
        "chars_per_token": chars_per_token,
        "totals": {k: dict(v) for k, v in totals.items()},
        "repositories": sorted(rows, key=lambda r: -(r["estimated_tokens"] or 0)),
    }
    if args.output:
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"written {args.output}")
    print(json.dumps(report["totals"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

