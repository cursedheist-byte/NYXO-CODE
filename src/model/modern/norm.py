"""Root-mean-square layer normalisation.

RMSNorm removes the mean-subtraction and the bias term of LayerNorm. The
result is one fewer reduction over the feature dimension and one fewer
parameter per normalised tensor, which matters at scale because there are
two norms per transformer block.

The reduction is always performed in float32 even under a bf16 autocast:
squared activations can overflow in bf16, and a silently inf norm destroys
the whole forward pass.
"""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Scale-only normalisation with a learned gain."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_dtype = x.dtype
        x32 = x.float()
        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # The gain is applied in float32 so that the normalisation is not
        # degraded by low-precision weights, then the result is cast back to
        # the activation dtype exactly once.
        normalised = x32 * inv_rms * self.weight.float()
        return normalised.to(original_dtype)
