"""Week 14 (S23): Bradley-Terry Reward Modeling & Best-of-N Goodhart Diagnostics."""
from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn


def bradley_terry_loss(
    r_chosen: torch.Tensor,
    r_rejected: torch.Tensor,
    center_coef: float = 1e-3,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute Bradley-Terry preference loss with optional reward-centering regularization."""
    raise NotImplementedError("Implement bradley_terry_loss in Week 14 (S23).")


class ScalarRewardModel(nn.Module):
    """Attaches a scalar value head `rm_head(h_eos)` onto `ckpt_sft`."""

    def __init__(self, backbone: nn.Module, d_model: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.rm_head = nn.Linear(d_model, 1, bias=False)

    def forward(self, input_ids: torch.Tensor, eos_positions: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement ScalarRewardModel.forward in Week 14 (S23).")
