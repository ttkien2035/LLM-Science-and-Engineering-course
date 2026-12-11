"""W13 S25–S26: GRPO, Dr. GRPO / DAPO Clip-Higher & Schulman k3 KL Estimator."""
from __future__ import annotations

import torch


def schulman_k3_kl(logp_policy: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Pointwise non-negative unbiased KL estimator: exp(ref - pi) - (ref - pi) - 1."""
    raise NotImplementedError("Implement in Week 13 Session 25 (lmse/posttrain/grpo.py)")


def grpo_dapo_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    rewards: torch.Tensor,
    action_mask: torch.Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    beta: float = 0.01,
    normalize_std: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Dr. GRPO / DAPO token-level policy gradient loss + k3 KL."""
    raise NotImplementedError("Implement in Week 13 Session 26 (lmse/posttrain/grpo.py)")
