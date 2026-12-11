"""W11 S21: Packed Base->Instruct SFT with Block-Diagonal Causal Attention Masks."""
from __future__ import annotations

import torch


def build_packed_attention_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Build (B, T, T) boolean mask isolating distinct packed documents (-1 = pad)."""
    raise NotImplementedError("Implement in Week 11 Session 21 (lmse/posttrain/sft.py)")


def build_packed_position_ids(doc_ids: torch.Tensor) -> torch.Tensor:
    """Reset RoPE position_ids to 0 at every new packed document boundary."""
    raise NotImplementedError("Implement in Week 11 Session 21 (lmse/posttrain/sft.py)")
