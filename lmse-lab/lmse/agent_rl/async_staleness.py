"""Week 20 (S32): Async Rollout Staleness Stress-Test & Truncated Importance Sampling (TIS/CISPO)."""
from __future__ import annotations

from collections import deque
from typing import Dict
import torch


def tis_grpo_loss(
    logp_curr: torch.Tensor,
    logp_behav: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    is_cap: float = 2.0,
) -> torch.Tensor:
    """Truncated Importance Sampling GRPO surrogate for off-policy stale rollouts."""
    raise NotImplementedError("Implement tis_grpo_loss in Week 20 (S32).")


class AsyncStalenessHarness:
    """Simulates weight-sync lag Δ ∈ {0, 1, 2, 4, 8} and straggler rollout queues."""

    def __init__(self, delay_steps: int = 0) -> None:
        self.delay_steps = delay_steps
        self.snapshot_queue: deque = deque(maxlen=max(1, delay_steps + 1))

    def measure_policy_drift(
        self, logp_curr: torch.Tensor, logp_behav: torch.Tensor, mask: torch.Tensor
    ) -> Dict[str, float]:
        """Report mean/p99 importance ratio, clip fraction, and effective sample size."""
        raise NotImplementedError("Implement AsyncStalenessHarness.measure_policy_drift in Week 20 (S32).")
