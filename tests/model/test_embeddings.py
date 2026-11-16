from __future__ import annotations

import pytest
import torch

from src.model import TokenPositionEmbeddings


def test_embeddings_return_expected_shape() -> None:
    module = TokenPositionEmbeddings(32, 16, 8, 0.0)
    output = module(torch.tensor([[1, 2, 3], [4, 5, 6]]))
    assert output.shape == (2, 3, 16)
    assert torch.isfinite(output).all()


def test_embeddings_reject_out_of_range_ids() -> None:
    module = TokenPositionEmbeddings(8, 16, 8, 0.0)
    with pytest.raises(ValueError, match="outside"):
        module(torch.tensor([[8]]))


def test_embeddings_reject_context_overflow() -> None:
    module = TokenPositionEmbeddings(8, 16, 2, 0.0)
    with pytest.raises(ValueError, match="exceeds"):
        module(torch.tensor([[1, 2, 3]]))
