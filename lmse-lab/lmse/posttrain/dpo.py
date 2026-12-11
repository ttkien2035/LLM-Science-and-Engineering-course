"""W12 S24: Direct Preference Optimization (DPO) & SimPO Losses with Displacement Telemetry."""
from __future__ import annotations

import torch


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return (loss, {'margin': ..., 'chosen_reward': ..., 'rejected_reward': ...})."""
    raise NotImplementedError("Implement in Week 12 Session 24 (lmse/posttrain/dpo.py)")
