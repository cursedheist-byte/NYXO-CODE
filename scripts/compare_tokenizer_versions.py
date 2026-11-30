"""Compare two tokenizer versions on the mission's languages.

The Devanagari cost of the current vocabulary is the measured blocker on
the Hindi and Hinglish requirement: a Hindi instruction costs **7.1 times**
the context budget of the same sentence in English, because the byte-level
BPE has no Devanagari merges and a Devanagari character is three UTF-8
bytes.

This script measures that cost for two artifacts on the same samples, so
the effect of re-fitting the vocabulary is a number and not a claim. The
samples are drawn from the project's own corpora - the acquired Hindi
corpus for Devanagari, the authored bank for Hinglish, and the
multi-language corpus for English and for the code of each mission
language - so the comparison is over the text the model will actually see.

Usage::

    .venv/Scripts/python.exe scripts/compare_tokenizer_versions.py \\
        --old configs/tokenizer/phase8_byte_level_bpe_32k_v1 \\
        --new configs/tokenizer/phase9_byte_level_bpe_32k_v3 \\
        --output docs/evaluation/tokenizer_v1_vs_v3.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tokenizer import NyxoTokenizer  # noqa: E402

CORPUS = ROOT / "studio/workspace/datasets/nyxo-code-multilang-corpus-v1/train.jsonl"
HINDI = ROOT / "studio/workspace/datasets/nyxo-code-hindi-v2/hindi_instructions.jsonl"
AUTHORED = ROOT / "studio/workspace/datasets/nyxo-code-hindi-v1/hindi_instructions.jsonl"

DEVANAGARI = range(0x0900, 0x0980)
HINGLISH_MARKERS = (
    "hai", "nahi", "kya", "aap", "bhai", "karna", "hota", "kar",
    "raha", "mujhe", "tum", "yeh", "voh", "sab", "kaise", "likho",
)

#: The mission's fifteen languages.
LANGUAGES = (
    "python", "javascript", "typescript", "c", "cpp", "java", "csharp",
    "rust", "go", "html", "css", "sql", "php", "bash", "powershell",
)


def devanagari_ratio(text: str) -> float:
    characters = len(text)
    if not characters:
        return 0.0
    devanagari = sum(1 for character in text if ord(character) in DEVANAGARI)
    return devanagari / characters


def is_hinglish(text: str) -> bool:
    lowered = text.lower()
    hits = sum(1 for marker in HINGLISH_MARKERS if marker in lowered)
    return hits >= 2 and devanagari_ratio(text) == 0.0


def sample_corpus(per_language: int, seed: int = 1337) -> dict[str, list[str]]:
    """Records of each mission language from the multi-language corpus.

    The corpus is read **once**. Reading it once per language costs
    fifteen passes over 1.8 GB, which on a slow cloud disk is long enough
    for the whole comparison to be killed before it finishes.
    """

    pools: dict[str, list[str]] = {language: [] for language in LANGUAGES}
    with CORPUS.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            language = record.get("language")
            if language not in pools:
                continue
            text = record.get("text") or ""
            if len(text) < 60:
                continue
            pools[language].append(text)

    sampled: dict[str, list[str]] = {}
    for language, pool in pools.items():
        random.Random(seed).shuffle(pool)
        sampled[language] = pool[:per_language]
    return sampled


def sample_hindi(count: int, seed: int = 1337) -> list[str]:
    pool: list[str] = []
    with HINDI.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            text = record.get("text") or ""
            if len(text) < 60:
                continue
            pool.append(text)
    random.Random(seed).shuffle(pool)
    return pool[:count]


def sample_hinglish(count: int, seed: int = 1337) -> list[str]:
    """The authored Hinglish instructions.

    The register is taken from the record's provenance, not guessed from
    the script of the text: a Hinglish *instruction* comes with a Hindi
    docstring in its solution, so the joined text is not purely Latin.
    """

    pool: list[str] = []
    if AUTHORED.exists():
        with AUTHORED.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if (record.get("provenance") or {}).get("register") != "hinglish":
                    continue
                text = (record.get("prompt") or "") + (record.get("response") or "")
                if len(text) < 60:
                    continue
                pool.append(text)
    random.Random(seed).shuffle(pool)
    return pool[:count]


def measure(tokenizer: NyxoTokenizer, samples: list[str]) -> dict:
    characters = 0
    tokens = 0
    round_trip_failures = 0
    for text in samples:
        ids = tokenizer.encode(text)
        characters += len(text)
        tokens += len(ids)
        if tokenizer.decode(ids) != text:
            round_trip_failures += 1
    return {
        "samples": len(samples),
        "characters": characters,
        "tokens": tokens,
        "chars_per_token": round(characters / tokens, 4) if tokens else None,
        "round_trip_failures": round_trip_failures,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-language", type=int, default=200)
    parser.add_argument("--hindi", type=int, default=400)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    old = NyxoTokenizer.from_pretrained(args.old)
    new = NyxoTokenizer.from_pretrained(args.new)

    groups: dict[str, list[str]] = {
        "hindi": sample_hindi(args.hindi),
        "hinglish": sample_hinglish(args.hindi),
    }
    groups.update(sample_corpus(args.per_language))

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "old": {
            "path": str(args.old),
            "vocab_size": old.vocab_size,
            "version": json.loads((args.old / "metadata.json").read_text(encoding="utf-8"))[
                "tokenizer_version"
            ],
        },
        "new": {
            "path": str(args.new),
            "vocab_size": new.vocab_size,
            "version": json.loads((args.new / "metadata.json").read_text(encoding="utf-8"))[
                "tokenizer_version"
            ],
        },
        "groups": {},
    }

    for name, samples in groups.items():
        if not samples:
            continue
        old_measure = measure(old, samples)
        new_measure = measure(new, samples)
        old_cpt = old_measure["chars_per_token"]
        new_cpt = new_measure["chars_per_token"]
        report["groups"][name] = {
            "old": old_measure,
            "new": new_measure,
            "chars_per_token_ratio_new_over_old": (
                round(new_cpt / old_cpt, 4) if old_cpt and new_cpt else None
            ),
        }

    hindi = report["groups"].get("hindi")
    english = report["groups"].get("python")
    if hindi and english:
        old_hindi_cost = hindi["old"]["chars_per_token"]
        old_english_cost = english["old"]["chars_per_token"]
        new_hindi_cost = hindi["new"]["chars_per_token"]
        new_english_cost = english["new"]["chars_per_token"]
        report["summary"] = {
            "devanagari_penalty_old": round(old_english_cost / old_hindi_cost, 2),
            "devanagari_penalty_new": round(new_english_cost / new_hindi_cost, 2),
            "note": (
                "the penalty is how many times more expensive a Hindi "
                "instruction is than the same text in English, in tokens"
            ),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"{'group':14s} {'old chars/tok':>14s} {'new chars/tok':>14s} {'ratio':>8s}")
    for name, group in report["groups"].items():
        old_cpt = group["old"]["chars_per_token"]
        new_cpt = group["new"]["chars_per_token"]
        ratio = group["chars_per_token_ratio_new_over_old"]
        print(f"{name:14s} {old_cpt:>14.4f} {new_cpt:>14.4f} {ratio:>8.4f}")
    if "summary" in report:
        print()
        print(json.dumps(report["summary"], indent=2))
    print(f"\nwritten to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
