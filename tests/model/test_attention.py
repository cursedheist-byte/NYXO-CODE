from __future__ import annotations

import torch

from src.model import CausalSelfAttention


def test_causal_mask_blocks_future_positions() -> None:
    module = CausalSelfAttention(16, 4, 0.0)
    module.eval()
    prefix = torch.randn(1, 3, 16)
    first = module(torch.cat([prefix, torch.zeros(1, 2, 16)], dim=1))[:, :3]
    changed_future = module(torch.cat([prefix, torch.full((1, 2, 16), 100.0)], dim=1))[:, :3]
    assert torch.allclose(first, changed_future, atol=1e-6, rtol=1e-5)


def test_causal_mask_has_expected_upper_triangle() -> None:
    mask = CausalSelfAttention.causal_mask(4, torch.device("cpu"))
    expected = torch.tensor(
        [[False, True, True, True], [False, False, True, True], [False, False, False, True], [False, False, False, False]]
    )
    assert torch.equal(mask, expected)


def test_attention_shapes_and_gradients() -> None:
    module = CausalSelfAttention(16, 4, 0.0)
    hidden = torch.randn(2, 5, 16, requires_grad=True)
    output = module(hidden)
    assert output.shape == hidden.shape
    output.square().mean().backward()
    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()
