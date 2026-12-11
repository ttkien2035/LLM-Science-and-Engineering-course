"""W5 S10: Fine-Grained Sparse MoE with Auxiliary-Loss-Free Dynamic Bias Balancing."""
from __future__ import annotations

import torch
import torch.nn as nn

from lmse.model.interfaces import LMConfig


class SparseMoELayer(nn.Module):
    def __init__(self, cfg: LMConfig, balance_mode: str = "aux_free") -> None:
        super().__init__()
        self.cfg = cfg
        self.balance_mode = balance_mode
        self.register_buffer("expert_bias", torch.zeros(max(1, cfg.num_experts)))

    @torch.no_grad()
    def update_load_bias(self, expert_counts: torch.Tensor, gamma: float = 1e-3) -> None:
        raise NotImplementedError("Implement in Week 5 Session 10 (lmse/model/moe.py)")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raise NotImplementedError("Implement in Week 5 Session 10 (lmse/model/moe.py)")
