from __future__ import annotations

import pytest
import torch

from src.model import DecoderOnlyTransformer, ModelConfig, load_checkpoint, save_checkpoint
from src.tokenizer import NyxoTokenizer


def test_checkpoint_save_load_preserves_logits(tmp_path, model, model_config, tokenizer) -> None:
    input_ids = torch.tensor([tokenizer.encode("def add(a, b):")[:8]], dtype=torch.long)
    model.eval()
    before = model(input_ids).logits
    path = tmp_path / "reference.pt"
    save_checkpoint(path, model, tokenizer, step=4, seed=7)
    restored = DecoderOnlyTransformer(model_config)
    metadata = load_checkpoint(path, restored, tokenizer)
    restored.eval()
    after = restored(input_ids).logits
    assert metadata["training_step"] == 4
    assert torch.allclose(before, after)


def test_checkpoint_rejects_tokenizer_version_mismatch(tmp_path, model, tokenizer) -> None:
    path = tmp_path / "reference.pt"
    save_checkpoint(path, model, tokenizer)
    changed = NyxoTokenizer.from_backend(
        tokenizer.backend,
        type(tokenizer.config).from_dict({**tokenizer.config.to_dict(), "version": "different"}),
    )
    with pytest.raises(ValueError, match="version"):
        load_checkpoint(path, model, changed)
