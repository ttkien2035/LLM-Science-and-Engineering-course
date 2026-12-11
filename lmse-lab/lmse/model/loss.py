"""W1 S01: Numerically stable Cross-Entropy + PaLM Z-Loss."""
from __future__ import annotations

import torch


def stable_cross_entropy_with_z_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    z_loss_coef: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute token-weighted cross-entropy + auxiliary z-loss in FP32.

    Args:
        logits: (B, T, V) raw unnormalized logits.
        targets: (B, T) integer target token IDs.
        mask: Optional (B, T) bool/float mask (1 for valid targets, 0 for ignore).
        z_loss_coef: Coefficient alpha for alpha * (log Z)^2.
    Returns:
        (total_loss, {"ce_loss": ..., "z_loss": ..., "max_abs_logit": ...})
    """
    raise NotImplementedError("Implement in Week 1 Session 01 (lmse/model/loss.py)")
