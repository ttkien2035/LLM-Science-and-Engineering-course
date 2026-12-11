"""Week 20 (S31): Quantitative Frontier Model Autopsy Calculator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal


@dataclass
class FrontierArchSpec:
    name: str
    arch_kind: Literal["dense_gqa", "mla_moe", "gqa_sliding_hybrid"]
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    vocab_size: int
    # Optional MLA / MoE fields
    mla_kv_lora_rank: int = 0
    mla_rope_dim: int = 0
    n_routed_experts: int = 0
    n_active_experts: int = 0
    n_shared_experts: int = 0
    dtype_bytes: int = 2


def audit_model_footprint(
    cfg: FrontierArchSpec,
    seq_len: int = 131072,
    batch: int = 1,
    gpu_hbm_gb: float = 80.0,
    gpu_tflops: float = 989.0,
) -> Dict[str, float]:
    """Compute active/total params, KV-cache GB at 128K, max batch, and implied MFU."""
    raise NotImplementedError("Implement audit_model_footprint in Week 20 (S31).")
