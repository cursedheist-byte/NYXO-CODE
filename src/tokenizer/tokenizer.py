"""Stable NYXO-CODE tokenizer interface."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from .config import TokenizerConfig
from .serialization import load_artifact, save_artifact


class NyxoTokenizer:
    """Project-owned wrapper around a documented tokenizer backend."""

    def __init__(
        self,
        backend: Tokenizer,
        config: TokenizerConfig,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._backend = backend
        self.config = config
        self.metadata = dict(metadata or {})
        self._validate_special_token_ids()

    @property
    def backend(self) -> Tokenizer:
        """Expose the backend for evaluation and controlled research tooling."""

        return self._backend

    @property
    def vocab_size(self) -> int:
        return self._backend.get_vocab_size()

    def _validate_special_token_ids(self) -> None:
        for expected_id, token in enumerate(self.config.special_tokens):
            actual_id = self._backend.token_to_id(token)
            if actual_id != expected_id:
                raise ValueError(
                    f"Special token {token!r} has ID {actual_id}; expected stable ID {expected_id}"
                )

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode text to token IDs without modifying the input string."""

        if not isinstance(text, str):
            raise TypeError("Tokenizer input must be a string")
        ids = list(self._backend.encode(text, add_special_tokens=False).ids)
        if add_special_tokens:
            ids = [self.special_token_id("<bos>"), *ids, self.special_token_id("<eos>")]
        return ids

    def token_strings(self, text: str) -> list[str]:
        """Return backend token strings for inspection."""

        return list(self._backend.encode(text, add_special_tokens=False).tokens)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Encode many texts at once.

        The Rust backend parallelises this internally, which is what makes
        loading a multi-hundred-thousand-record corpus practical at training
        start-up: the single-text path is roughly an order of magnitude
        slower on the same data.
        """

        if not isinstance(texts, list):
            raise TypeError("encode_batch expects a list of strings")
        return [list(encoding.ids) for encoding in self._backend.encode_batch(texts)]

    def decode(
        self,
        ids: Iterable[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs, optionally omitting the reserved namespace."""

        return self._backend.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def token_id(self, token: str) -> int | None:
        return self._backend.token_to_id(token)

    def special_token_id(self, token: str) -> int:
        token_id = self.token_id(token)
        if token_id is None:
            raise KeyError(f"Unknown special token: {token}")
        return token_id

    def id_to_token(self, token_id: int) -> str | None:
        return self._backend.id_to_token(token_id)

    def save_pretrained(
        self,
        output_dir: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        combined_metadata = dict(self.metadata)
        if metadata:
            combined_metadata.update(metadata)
        return save_artifact(self._backend, self.config, output_dir, combined_metadata)

    @classmethod
    def from_pretrained(cls, artifact_dir: str | Path) -> "NyxoTokenizer":
        backend, config, metadata = load_artifact(artifact_dir)
        return cls(backend, config, metadata)

    @classmethod
    def from_backend(
        cls,
        backend: Tokenizer,
        config: TokenizerConfig,
        metadata: dict[str, Any] | None = None,
    ) -> "NyxoTokenizer":
        return cls(backend, config, metadata)

    def __len__(self) -> int:
        return self.vocab_size
