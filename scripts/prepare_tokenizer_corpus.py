"""Prepare the tokenizer training corpus for the Phase-8 tokenizer.

A tokenizer vocabulary is only as good as the material it was fitted on. The
Phase-7 tokenizer was fitted on 156,960 *Python-dominated chunk* records and
ended up with 3.198 characters per token for Latin text and 1.693 for
Devanagari — the latter because the training corpus contained only 74
Devanagari chunks.

This script builds a **language-balanced** sample from the multi-language
corpus so that:

* every target language contributes a meaningful number of samples;
* the largest language does not dominate the merge table;
* a dedicated Devanagari / Hindi-Hinglish slice is present, so that the
  mission's requirement to understand informal, Hindi and Hinglish
  instructions is represented in the vocabulary rather than being an
  out-of-vocabulary space.

The output is a plain JSONL file with a ``text`` field, which is the input
format ``scripts/train_tokenizer.py`` expects.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CORPUS = ROOT / "studio/workspace/datasets/nyxo-code-multilang-corpus-v1/train.jsonl"
DEFAULT_OUTPUT = ROOT / "studio/workspace/multilang_stage/tokenizer_corpus.jsonl"

# The languages the mission prioritises.
PRIORITY = (
    "python",
    "javascript",
    "typescript",
    "c",
    "cpp",
    "java",
    "csharp",
    "rust",
    "go",
    "html",
    "css",
    "sql",
    "php",
    "bash",
    "powershell",
)

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
LATIN = re.compile(r"[A-Za-z]")


def classify_script(text: str) -> str:
    """Classify a record by the script its prose is written in."""

    devanagari = len(DEVANAGARI.findall(text))
    latin = len(LATIN.findall(text))
    if devanagari > 0 and devanagari * 4 >= latin:
        return "devanagari"
    if latin:
        return "latin"
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument(
        "--extra-corpus",
        type=Path,
        action="append",
        default=[],
        help=(
            "another corpus to scan for the Devanagari slice; repeatable. The "
            "multi-language corpus holds two Devanagari records, so the "
            "vocabulary has no merges for the script unless a Hindi corpus "
            "is added here."
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-language", type=int, default=12000)
    parser.add_argument("--devanagari-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    if not args.corpus.exists():
        raise FileNotFoundError(f"corpus not found: {args.corpus}")
    for extra in args.extra_corpus:
        if not extra.exists():
            raise FileNotFoundError(f"corpus not found: {extra}")

    rng = random.Random(args.seed)
    by_language: dict[str, list[str]] = defaultdict(list)
    devanagari: list[str] = []
    total = 0

    for corpus_path in [args.corpus, *args.extra_corpus]:
        with corpus_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = record.get("text") or ""
                if len(text) < 40:
                    continue
                total += 1
                language = record.get("language") or "unknown"
                script = classify_script(text)
                if script == "devanagari":
                    devanagari.append(text)
                elif language in PRIORITY:
                    by_language[language].append(text)

    print(f"scanned {total:,} records")
    print(f"devanagari records: {len(devanagari):,}")
    print(f"per-language pools: { {k: len(v) for k, v in by_language.items()} }")

    selected: list[str] = []
    for language in PRIORITY:
        pool = by_language.get(language, [])
        if not pool:
            print(f"  ! no records for {language}")
            continue
        rng.shuffle(pool)
        selected.extend(pool[: args.per_language])
        print(f"  {language}: {min(len(pool), args.per_language):,} selected")

    rng.shuffle(devanagari)
    selected.extend(devanagari[: args.devanagari_samples])
    print(f"  devanagari/hindi: {min(len(devanagari), args.devanagari_samples):,} selected")

    rng.shuffle(selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for text in selected:
            handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    characters = sum(len(text) for text in selected)
    print(f"written {len(selected):,} samples / {characters:,} characters -> {args.output}")
    print(f"average length {characters // max(1, len(selected)):,} characters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
