"""Week 2 (S04): Qwen-Compatible TransformerLM, RMSNorm, SwiGLU & RoPE/YaRN.

Starter module for LMSE Learning Studio (`lmse-lab`).
Implements the canonical `TransformerLM` backbone that loads Qwen2.5/Qwen3 weights
directly in Week 12 (`hf_bridge.py`) without abandoning the Act I codebase.
"""
from __future__ import annotations

from typing import Literal, Optional, Tuple
import torch
import torch.nn as nn

from lmse.model.interfaces import LMConfig, SequenceMixer

RoPEMode = Literal["rope", "pi", "ntk", "yarn"]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in FP32 for BF16 safety)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement RMSNorm in Week 2 (S04).")


class RotaryEmbedding(nn.Module):
    """Split-half RoPE with PI, NTK-aware, and YaRN context-extension modes."""

    def __init__(
        self,
        head_dim: int,
        base: float = 10000.0,
        max_seq_len: int = 4096,
        mode: RoPEMode = "rope",
        scale_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.max_seq_len = max_seq_len
        self.mode = mode
        self.scale_factor = scale_factor

    def get_cos_sin(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("Implement RotaryEmbedding.get_cos_sin in Week 2 (S04).")


def apply_rope_split_half(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply split-half RoPE matching Qwen2.5 / Qwen3 / Llama HF weight layout."""
    raise NotImplementedError("Implement apply_rope_split_half in Week 2 (S04).")


class SwiGLU(nn.Module):
    """Gated MLP: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement SwiGLU.forward in Week 2 (S04).")


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer block accepting any pluggable `SequenceMixer`."""

    def __init__(self, cfg: LMConfig, mixer: SequenceMixer) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mixer = mixer
        self.post_attention_layernorm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        kv_cache: Optional[object] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[object]]:
        raise NotImplementedError("Implement TransformerBlock.forward in Week 2 (S04).")


class TransformerLM(nn.Module):
    """Complete Qwen-compatible Decoder Language Model with pluggable mixers."""

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        raise NotImplementedError("Implement TransformerLM.__init__ in Week 2 (S04).")

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        kv_cache: Optional[object] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError("Implement TransformerLM.forward in Week 2 (S04).")
