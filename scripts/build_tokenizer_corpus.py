"""Assemble a deterministic, license-approved tokenizer research corpus.

Reads Studio's per-repository ``samples.jsonl`` files for repositories whose
licence is approved and whose import completed, then draws a bounded reservoir
from each source so large repositories cannot dominate tokenizer training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "studio" / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "studio" / "backend"))

from app.db import SessionLocal  # noqa: E402
from app.models import Repository  # noqa: E402

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
HINGLISH_WORDS = (
    " hai ",
    " nahi ",
    " kya ",
    " aap ",
    " bhai ",
    " karna ",
    " hota ",
    " kar ",
    " raha ",
    " mujhe ",
    " tum ",
    " yeh ",
    " voh ",
    " bhi ",
    " sab ",
    " kaise ",
)


def _script(text: str) -> str:
    if DEVANAGARI.search(text):
        return "devanagari"
    lowered = f" {text.lower()} "
    if sum(lowered.count(word) for word in HINGLISH_WORDS) >= 2:
        return "hinglish"
    return "latin"


def _reservoir(path: Path, size: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    reservoir: list[dict[str, Any]] = []
    total = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            if len(reservoir) < size:
                reservoir.append(json.loads(line))
                continue
            index = rng.randrange(total)
            if index < size:
                reservoir[index] = json.loads(line)
    return reservoir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "studio" / "workspace" / "tokenizer_research")
    parser.add_argument("--per-repo", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--eval-share", type=float, default=0.05)
    args = parser.parse_args()

    with SessionLocal() as session:
        repositories = (
            session.query(Repository)
            .filter(
                Repository.status == "completed",
                Repository.license_status == "approved",
                Repository.excluded.is_(False),
                Repository.source_kind == "remote",
            )
            .order_by(Repository.name)
            .all()
        )
        rows = [
            {"id": item.id, "name": item.name, "url": item.url, "license": item.license_spdx}
            for item in repositories
        ]

    args.output.mkdir(parents=True, exist_ok=True)
    train_path = args.output / "corpus_train.jsonl"
    eval_path = args.output / "corpus_eval.jsonl"
    repositories_used: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    scripts: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    train_count = 0
    eval_count = 0
    chars = 0

    with train_path.open("w", encoding="utf-8", newline="\n") as train_handle, eval_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as eval_handle:
        for row in rows:
            sample_path = ROOT / "studio" / "workspace" / "repos" / row["id"] / "samples.jsonl"
            if not sample_path.is_file():
                skipped.append({"repository": row["name"], "reason": "samples_missing"})
                continue
            seed = int(hashlib.sha256(row["id"].encode("utf-8")).hexdigest()[:8], 16)
            drawn = _reservoir(sample_path, args.per_repo, seed)
            kept = 0
            repo_chars = 0
            for sample in drawn:
                text = sample.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                metadata = sample.get("metadata") or {}
                language = str(metadata.get("programming_language") or "unknown")
                digest = hashlib.sha256(sample.get("id", text).encode("utf-8")).hexdigest()
                bucket = int(digest[:8], 16) / 0xFFFFFFFF
                payload = {
                    "id": sample.get("id"),
                    "repository": row["name"],
                    "repository_id": row["id"],
                    "language": language,
                    "path": metadata.get("path"),
                    "script": _script(text),
                    "text": text,
                }
                line = json.dumps(payload, ensure_ascii=False) + "\n"
                if bucket < args.eval_share:
                    eval_handle.write(line)
                    eval_count += 1
                else:
                    train_handle.write(line)
                    train_count += 1
                kept += 1
                repo_chars += len(text)
                scripts[payload["script"]] += 1
                languages[language] += 1
            chars += repo_chars
            repositories_used.append(
                {
                    "name": row["name"],
                    "url": row["url"],
                    "license": row["license"],
                    "available_drawn": len(drawn),
                    "kept": kept,
                    "characters": repo_chars,
                }
            )

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "per_repository_sample_cap": args.per_repo,
        "eval_share": args.eval_share,
        "train_samples": train_count,
        "eval_samples": eval_count,
        "characters": chars,
        "scripts": dict(scripts),
        "languages": dict(languages.most_common()),
        "repositories": repositories_used,
        "skipped": skipped,
        "sources": ["studio/workspace/repos/*/samples.jsonl"],
        "notes": (
            "Reservoir sampling is deterministic per repository id. Only completed, "
            "license-approved, non-excluded remote repositories are included."
        ),
    }
    (args.output / "corpus_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: manifest[k] for k in ("train_samples", "eval_samples", "characters", "scripts")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
