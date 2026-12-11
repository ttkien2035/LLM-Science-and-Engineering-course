"""W5 S09: Multi-Head Latent Attention (MLA) with Matrix Absorption & Decoupled RoPE."""
from __future__ import annotations

from typing import Any
import torch

from lmse.model.interfaces import LMConfig, SequenceMixer


class MultiHeadLatentAttention(SequenceMixer):
    """DeepSeek-V2/V3 MLA supporting both materialized prefill and absorbed decode."""

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Any = None,
        attention_mask: torch.Tensor | None = None,
        use_absorption: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        raise NotImplementedError("Implement in Week 5 Session 09 (lmse/model/mla.py)")
