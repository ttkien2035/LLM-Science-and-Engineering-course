from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class LMConfig:
    """Qwen-compatible decoder configuration supporting pluggable SequenceMixers."""

    vocab_size: int = 32768
    hidden_size: int = 768
    intermediate_size: int = 2048
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    head_dim: int = 64
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    qk_norm: bool = True
    tie_word_embeddings: bool = True
    mixer_type: str = "gqa"  # "gqa" | "mla" | "deltanet" | "ttt" | "hybrid"
    mla_kv_lora_rank: int = 192
    mla_rope_head_dim: int = 32
    num_experts: int = 1
    num_experts_per_tok: int = 1
    num_shared_experts: int = 0
    mup_base_width: int | None = None


class SequenceMixer(nn.Module, ABC):
    """Unified interface for GQA, MLA, Triton FlashAttention, and DeltaNet/TTT mixers."""

    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Any = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any]:
        """Mix information across sequence positions and return (output, updated_cache)."""
