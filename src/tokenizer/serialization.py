"""Versioned tokenizer artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from .config import TokenizerConfig
from .special_tokens import special_token_ids

TOKENIZER_FILENAME = "tokenizer.json"
CONFIG_FILENAME = "config.json"
METADATA_FILENAME = "metadata.json"


def save_artifact(
    backend: Tokenizer,
    config: TokenizerConfig,
    output_dir: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save tokenizer JSON, configuration, and provenance metadata."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    backend.save(str(destination / TOKENIZER_FILENAME))
    config.save(destination / CONFIG_FILENAME)

    combined_metadata: dict[str, Any] = {
        "artifact_schema_version": 1,
        "tokenizer_version": config.version,
        "algorithm": config.algorithm,
        "vocab_size": backend.get_vocab_size(),
        "special_token_ids": special_token_ids(config.special_tokens),
    }
    if metadata:
        combined_metadata.update(metadata)
    (destination / METADATA_FILENAME).write_text(
        json.dumps(combined_metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def load_artifact(
    artifact_dir: str | Path,
) -> tuple[Tokenizer, TokenizerConfig, dict[str, Any]]:
    """Load and validate a tokenizer artifact directory."""

    source = Path(artifact_dir)
    backend = Tokenizer.from_file(str(source / TOKENIZER_FILENAME))
    config = TokenizerConfig.load(source / CONFIG_FILENAME)
    metadata = json.loads((source / METADATA_FILENAME).read_text(encoding="utf-8"))

    expected_ids = special_token_ids(config.special_tokens)
    actual_ids = {token: backend.token_to_id(token) for token in config.special_tokens}
    if actual_ids != expected_ids:
        raise ValueError(
            f"Special-token IDs are not stable for {source}: expected {expected_ids}, got {actual_ids}"
        )
    if metadata.get("algorithm") != config.algorithm:
        raise ValueError("Artifact metadata algorithm does not match its configuration")
    return backend, config, metadata
