"""Train a NYXO-CODE tokenizer artifact from local text or JSONL input."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tokenizers

from src.tokenizer import NyxoTokenizer, TokenizerConfig, train_from_files, train_from_texts


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def _load_jsonl(path: Path, text_field: str) -> list[str]:
    texts: list[str] = []
    # Iterate the handle, not splitlines(): code samples can contain Unicode
    # line separators (U+2028/U+2029) that are legal inside a JSON string but
    # would be split into broken records by str.splitlines().
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            value = record.get(text_field)
            if not isinstance(value, str):
                raise ValueError(f"{path}:{line_number} field {text_field!r} must be a string")
            texts.append(value)
    return texts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, type=Path)
    parser.add_argument("--input-format", choices=("text", "jsonl"), default="text")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--algorithm", default="byte_level_bpe")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--force", action="store_true", help="replace an existing artifact directory")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = [path.resolve() for path in args.input]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Input file(s) not found: {missing}")

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise FileExistsError(f"Output directory is not empty; use --force: {output_dir}")

    config = TokenizerConfig(
        algorithm=args.algorithm,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        version=args.version,
    )
    if args.input_format == "jsonl":
        texts: list[str] = []
        for path in paths:
            texts.extend(_load_jsonl(path, args.text_field))
        backend = train_from_texts(texts, config)
        sample_count = len(texts)
    else:
        backend = train_from_files(paths, config)
        sample_count = sum(len(path.read_text(encoding="utf-8").splitlines()) for path in paths)

    metadata: dict[str, Any] = {
        "project": "NYXO-CODE",
        "tool": "scripts/train_tokenizer.py",
        "tokenizers_version": tokenizers.__version__,
        "training_input": {
            "format": args.input_format,
            "text_field": args.text_field if args.input_format == "jsonl" else None,
            "paths": [_display_path(path) for path in paths],
            "sha256": {
                _display_path(path): _sha256(path)
                for path in paths
            },
            "sample_count": sample_count,
            "source_kind": "local synthetic fixture" if "fixture" in str(paths[0]) else "local file",
            "license_status": "original project-authored fixture or owner-approved local input; review required for external data",
        },
        "determinism": {
            "seed": None,
            "input_order_preserved": True,
            "normalization": config.normalization,
        },
    }
    artifact = NyxoTokenizer.from_backend(backend, config, metadata)
    artifact.save_pretrained(output_dir)
    print(json.dumps({
        "output_dir": str(output_dir),
        "algorithm": config.algorithm,
        "vocab_size": artifact.vocab_size,
        "special_token_ids": {
            token: artifact.token_id(token) for token in config.special_tokens
        },
        "sample_count": sample_count,
        "tokenizers_version": tokenizers.__version__,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
