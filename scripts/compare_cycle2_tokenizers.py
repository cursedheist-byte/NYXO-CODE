"""Compare the active 512 tokenizer with the Phase 7 8K tokenizer on test-split text.

Read-only measurement: tokenizers only, no model, no training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import tokenizer_artifact_id  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.splitting import SplitAssignment  # noqa: E402

PROCESSED_PATH = ROOT / "studio/workspace/datasets/9510e2bbd569455f800192021b8b498e/deduplicated.jsonl"
SPLIT_PATH = PROCESSED_PATH.parent / "split_assignment.json"
TOKENIZERS = {
    "active_512": ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1",
    "phase7_8k": ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1",
}
IDENTIFIER = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]{3,}")
OUT = ROOT / "docs/evaluation/phase7_cycle2_tokenizer_comparison.json"
SAMPLE_PER_SPLIT = 2000
CONTEXT = 256


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def measure(tokenizer: NyxoTokenizer, texts: list[str], identifiers: list[str]) -> dict[str, Any]:
    lengths: list[int] = []
    chars = 0
    tokens = 0
    roundtrip_ok = 0
    unk_hits = 0
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=True)
        lengths.append(len(ids))
        chars += len(text)
        tokens += len(ids)
        unk_hits += sum(1 for token_id in ids if tokenizer.decode([token_id]) == "<unk>")
        roundtrip_ok += int(tokenizer.decode(ids, skip_special_tokens=True) == text)
    ordered = sorted(lengths)
    identifier_tokens = [
        len(tokenizer.encode(identifier, add_special_tokens=False)) for identifier in identifiers
    ]
    return {
        "samples": len(texts),
        "chars_per_token": round(chars / tokens, 4),
        "median_tokens": ordered[len(ordered) // 2],
        "p90_tokens": ordered[int(len(ordered) * 0.9)],
        "p99_tokens": ordered[int(len(ordered) * 0.99)],
        "fit_256": round(sum(1 for value in lengths if value <= CONTEXT) / len(lengths), 4),
        "tokens_per_identifier": round(statistics.mean(identifier_tokens), 4),
        "identifiers": len(identifier_tokens),
        "roundtrip_exact": round(roundtrip_ok / len(texts), 4),
        "unk_tokens": unk_hits,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-per-split", type=int, default=SAMPLE_PER_SPLIT)
    args = parser.parse_args()

    assignment = SplitAssignment.load(SPLIT_PATH)
    wanted = {
        split: set() for split in ("train", "validation", "test")
    }
    ranked: dict[str, list[tuple[str, str]]] = {split: [] for split in wanted}
    with PROCESSED_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            split = assignment.sample_to_split.get(record["sample_id"])
            if split in ranked:
                ranked[split].append((record["sample_id"], record["text"]))
    texts_by_split = {}
    for split, items in ranked.items():
        items.sort(key=lambda item: sha256(item[0]))
        texts_by_split[split] = [text for _, text in items[: args.sample_per_split]]

    identifiers = sorted({match for text in texts_by_split["test"] for match in IDENTIFIER.findall(text)})
    identifiers.sort(key=lambda item: sha256(item))
    identifiers = identifiers[:500]

    results: dict[str, Any] = {
        "schema_version": 1,
        "purpose": "select the tokenizer for Phase 7 Cycle 2 by measured quality",
        "context_tokens": CONTEXT,
        "sample_per_split": args.sample_per_split,
        "identifier_sample": len(identifiers),
        "tokenizers": {},
    }
    for label, path in TOKENIZERS.items():
        tokenizer = NyxoTokenizer.from_pretrained(path)
        entry = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "version": tokenizer.config.version,
            "vocab_size": tokenizer.vocab_size,
            "artifact_id": tokenizer_artifact_id(tokenizer),
            "splits": {
                split: measure(tokenizer, texts, identifiers)
                for split, texts in texts_by_split.items()
            },
        }
        probe = "def add(a, b):\n    return a + b  # Hinglish: yeh function do numbers ko add karta hai\n"
        entry["probe"] = {
            "text": probe,
            "tokens": len(tokenizer.encode(probe, add_special_tokens=False)),
            "roundtrip": tokenizer.decode(tokenizer.encode(probe, add_special_tokens=False)) == probe,
        }
        results["tokenizers"][label] = entry
        print(label, json.dumps(entry["splits"]["test"], indent=1))

    base_params = 4_935_680
    for label, entry in results["tokenizers"].items():
        entry["model_params_with_vocab"] = base_params - 512 * 256 + entry["vocab_size"] * 256
    results["selection"] = {
        "rule": "highest test-split fit at 256 tokens with the best chars/token, "
        "excluding any tokenizer trained on test text",
        "active_512_training_split": "phase2 fixture / corpus chunks",
        "phase7_8k_training_split": "nyxo-code-coding-corpus-v2 train split only",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
