"""Week 11 (S18 Companion): 3D/4D Parallelism & FP8 Blockwise Scaling Simulator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import torch


@dataclass
class ClusterSpec:
    num_gpus: int = 64
    gpu_tflops_bf16: float = 989.0
    gpu_hbm_gb: float = 80.0
    nvlink_bw_gbps: float = 450.0
    ib_bw_gbps: float = 50.0


def simulate_3d_parallel(
    total_params: int,
    n_layers: int,
    d_model: int,
    seq_len: int,
    micro_batch: int,
    grad_accum: int,
    dp: int,
    tp: int,
    pp: int,
    cluster: ClusterSpec | None = None,
) -> Dict[str, float]:
    """Compute per-rank HBM footprint, PP bubble %, and TP/DP/PP comm latencies."""
    raise NotImplementedError("Implement simulate_3d_parallel in Week 11 (S18).")


def simulate_fp8_e4m3_blockwise(
    tensor: torch.Tensor, block_size: int = 128
) -> torch.Tensor:
    """Simulate E4M3 quantization with 1×128 / 128×128 blockwise scaling factors."""
    raise NotImplementedError("Implement simulate_fp8_e4m3_blockwise in Week 11 (S18).")
