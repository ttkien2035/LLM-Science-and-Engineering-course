"""Week 9 (S16): Triton FlashAttention-2 Backward Kernel & Autograd Integration."""
from __future__ import annotations

from typing import Tuple
import torch

from lmse.kernels.flash_fwd import triton_flash_attn_fwd


def triton_flash_attn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    L: torch.Tensor,
    do: torch.Tensor,
    causal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute attention weights tile-by-tile and return `(dq, dk, dv)`."""
    raise NotImplementedError("Implement triton_flash_attn_bwd in Week 9 (S16).")


class TritonFlashAttention(torch.autograd.Function):
    """Drop-in autograd wrapper for `CausalSelfAttention` in `lmse/model/attention.py`."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True):
        out, L = triton_flash_attn_fwd(q, k, v, causal=causal)
        ctx.save_for_backward(q, k, v, out, L)
        ctx.causal = causal
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, out, L = ctx.saved_tensors
        dq, dk, dv = triton_flash_attn_bwd(q, k, v, out, L, do, causal=ctx.causal)
        return dq, dk, dv, None
