"""W2 S03–S04: RMSNorm, Split-Half RoPE/YaRN, and CausalSelfAttention(SequenceMixer)."""
from __future__ import annotations

from typing import Any
import torch
import torch.nn as nn

from lmse.model.interfaces import LMConfig, SequenceMixer


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement in Week 2 Session 03 (lmse/model/attention.py)")


def apply_rope_split_half(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Qwen/Llama-compatible split-half rotary embedding on (B, H, T, D)."""
    raise NotImplementedError("Implement in Week 2 Session 04 (lmse/model/attention.py)")


class CausalSelfAttention(SequenceMixer):
    """Grouped-Query Attention with optional QK-Norm and KV caching."""

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Any = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any]:
        raise NotImplementedError("Implement in Week 2 Session 03 (lmse/model/attention.py)")
