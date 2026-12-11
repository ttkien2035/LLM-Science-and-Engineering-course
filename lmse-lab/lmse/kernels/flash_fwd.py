"""Week 8 (S15): GPU Roofline & Triton FlashAttention-2 Forward Kernel."""
from __future__ import annotations

from typing import Tuple
import torch


def triton_flash_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute tiled FlashAttention forward returning `(out, logsumexp_L)`.

    Requirements:
    - Support arbitrary unaligned sequence lengths T and head dims d in {64, 128}.
    - Accumulate `m_i`, `l_i`, and `acc` strictly in FP32 even for BF16/FP16 inputs.
    - Skip strictly masked upper-triangular tiles when `causal=True`.
    """
    raise NotImplementedError("Implement triton_flash_attn_fwd in Week 8 (S15).")
