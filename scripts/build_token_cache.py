"""Build the packed token cache for a corpus.

Tokenising the multi-language corpus costs several minutes, so the
result is cached on disk as a packed ``uint16`` array plus an offset
table. The cache key covers the source file's size and modification time
and the tokenizer version, so a rebuilt corpus or a new tokenizer
automatically invalidates it.

Usage::

    .venv/Scripts/python.exe scripts/build_token_cache.py \\
        --dataset-dir studio/workspace/datasets/nyxo-code-multilang-corpus-v1 \\
        --tokenizer configs/tokenizer/phase8_byte_level_bpe_32k_v1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.modern.data import build_record_stores  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--max-sequence-length", type=int, default=1024)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["train", "validation"])
    parser.add_argument("--prune-stale", action="store_true", help="remove cache files that no longer match")
    args = parser.parse_args()

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    cache_dir = args.cache_dir or (args.dataset_dir.parent / "token_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.prune_stale:
        removed = 0
        freed = 0
        for path in sorted(cache_dir.glob("*")):
            if path.is_file():
                freed += path.stat().st_size
                path.unlink()
                removed += 1
        print(f"removed {removed} stale cache files ({freed / 1024**2:.1f} MB)")

    started = time.perf_counter()
    stores = build_record_stores(
        args.dataset_dir,
        tokenizer,
        max_length=args.max_sequence_length,
        splits=tuple(args.splits),
        cache_dir=cache_dir,
    )
    summary = {
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "cache_dir": str(cache_dir),
        "splits": {
            name: {
                "records": len(store),
                "tokens": int(store.corpus.tokens.shape[0]),
            }
            for name, store in stores.items()
        },
        "files": [
            {"name": path.name, "bytes": path.stat().st_size}
            for path in sorted(cache_dir.glob("*"))
            if path.is_file()
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
