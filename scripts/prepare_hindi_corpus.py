"""Prepare the acquired Hindi instruction corpus in the project's record schema.

The authored Hindi and Hinglish bank (``src/training/data/hindi_corpus.py``)
is 246 instructions - a *seed*, not a corpus. Two things follow from that:

* the tokenizer has no Devanagari merges, because the Devanagari slice of
  its training corpus was two records, and a Hindi instruction costs 7.1
  times the context budget of the same sentence in English; and
* the model has never been trained on a Hindi instruction at scale, so it
  has no idea what a Hindi instruction asks for.

This script converts an acquired Hindi instruction dataset into the
project's record schema, so that the corpus builder can consume it as a
pool and the tokenizer corpus builder can draw a real Devanagari slice
from it.

Source: ``sam2ai/hindi_alpaca_dolly_67k`` - **Apache-2.0**, not gated,
67,017 records in the alpaca schema (``instruction`` / ``input`` /
``output``). The licence is recorded in every record's provenance and in
the dataset manifest, because the project treats the licence of every
external source as part of the record, not as an afterthought.

Usage::

    .venv/Scripts/python.exe scripts/prepare_hindi_corpus.py \\
        --dataset-dir studio/workspace/datasets/nyxo-code-hindi-v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: The acquired source. Apache-2.0, not gated, 67,017 records.
SOURCE = (
    ROOT
    / "studio/workspace/external/sam2ai__hindi_alpaca_dolly_67k/train.parquet"
)
SOURCE_ID = "sam2ai/hindi_alpaca_dolly_67k"
SOURCE_LICENSE = "Apache-2.0"

DEFAULT_DATASET_DIR = ROOT / "studio/workspace/datasets/nyxo-code-hindi-v2"
DATASET_VERSION = "nyxo-code-hindi-v2"

#: The same instruction template the multi-language corpus uses, so that a
#: Hindi instruction is presented to the model exactly like an English one.
INSTRUCTION_TEMPLATE = "### Instruction:\n{instruction}\n### Input:\n### Response:\n"

DEVANAGARI = range(0x0900, 0x0980)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def devanagari_characters(text: str) -> int:
    return sum(1 for character in text if ord(character) in DEVANAGARI)


def latin_characters(text: str) -> int:
    return sum(1 for character in text if character.isascii() and character.isalpha())


def is_hindi(text: str) -> bool:
    """Whether the text is predominantly Devanagari.

    The same rule the tokenizer corpus builder uses, so that the two agree
    on what "a Hindi record" is.
    """

    devanagari = devanagari_characters(text)
    latin = latin_characters(text)
    return devanagari > 0 and devanagari * 4 >= latin


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--min-devanagari-ratio", type=float, default=0.25)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.source.exists():
        print(
            f"source not found: {args.source}\n"
            "download it first - the artefact is a parquet file from "
            f"https://huggingface.co/datasets/{SOURCE_ID}",
            flush=True,
        )
        return 1

    import pyarrow.parquet as pq

    table = pq.read_table(args.source)
    instruction = table.column("instruction").to_pylist()
    context = table.column("input").to_pylist()
    output = table.column("output").to_pylist()
    identifier = table.column("id").to_pylist()

    args.dataset_dir.mkdir(parents=True, exist_ok=True)
    target = args.dataset_dir / "hindi_instructions.jsonl"

    kept = 0
    skipped_empty = 0
    skipped_not_hindi = 0
    devanagari_characters_total = 0
    seen: set[str] = set()

    with target.open("w", encoding="utf-8") as handle:
        for index in range(len(instruction)):
            prompt_body = (instruction[index] or "").strip()
            answer = (output[index] or "").strip()
            extra = (context[index] or "").strip()
            if not prompt_body or not answer:
                skipped_empty += 1
                continue

            # The alpaca schema puts the optional input in its own field;
            # the project's template has an "### Input:" section, so it
            # goes there.
            body = prompt_body if not extra else f"{prompt_body}\n\n{extra}"
            prompt = INSTRUCTION_TEMPLATE.format(instruction=body)
            text = prompt + answer

            if not is_hindi(text):
                skipped_not_hindi += 1
                continue

            digest = sha256_text(text)
            if digest in seen:
                continue
            seen.add(digest)

            devanagari_characters_total += devanagari_characters(text)
            record = {
                "sample_id": f"hindi-v2:{digest[:16]}",
                "task_type": "instruction",
                "pool": "instruction_hindi_external",
                "category": "instruction_hindi",
                "level": "unspecified",
                "language": "hi",
                "origin": "sourced_external",
                "split": "train",
                "prompt": prompt,
                "response": answer,
                "text": text,
                "prompt_tokens": 0,
                "token_count": 0,
                "response_tokens": 0,
                "sha256": digest,
                "provenance": {
                    "source": SOURCE_ID,
                    "license_spdx": SOURCE_LICENSE,
                    "row": identifier[index] or index,
                    "register": "hindi",
                },
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    manifest = {
        "schema_version": 1,
        "dataset_version": DATASET_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": (
            "Hindi instruction corpus for the v3 tokenizer's Devanagari slice "
            "and for the model's Hindi instruction-following"
        ),
        "source": {
            "id": SOURCE_ID,
            "license_spdx": SOURCE_LICENSE,
            "gated": False,
            "path": str(args.source),
        },
        "counts": {
            "kept": kept,
            "skipped_empty": skipped_empty,
            "skipped_not_devanagari": skipped_not_hindi,
            "devanagari_characters": devanagari_characters_total,
        },
    }
    (args.dataset_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"kept {kept:,} Hindi instruction records")
    print(f"skipped {skipped_empty:,} empty and {skipped_not_hindi:,} non-Devanagari")
    print(f"Devanagari characters: {devanagari_characters_total:,}")
    print(f"written to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
