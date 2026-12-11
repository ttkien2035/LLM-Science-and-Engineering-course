"""Week 4 (S07): From-Scratch AdamW, Global L2 Grad Clipping & WSD Scheduler.

No `torch.optim.AdamW` wrapper allowed — implement decoupled weight decay,
separate 2D/1D parameter groups, bias-corrected moments, and branchable WSD decay.
"""
from __future__ import annotations

from typing import Iterable, Literal, Tuple
import torch
from torch.optim import Optimizer

DecayShape = Literal["cosine", "1-sqrt", "linear"]


def clip_grad_global_norm_(
    params: Iterable[torch.nn.Parameter], max_norm: float
) -> float:
    """Compute global L2 gradient norm in FP32 and scale gradients in-place."""
    raise NotImplementedError("Implement clip_grad_global_norm_ in Week 4 (S07).")


class AdamW(Optimizer):
    """Decoupled AdamW implemented from scratch with explicit 2D vs 1D decay groups."""

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        raise NotImplementedError("Implement AdamW.step from scratch in Week 4 (S07).")


class WSDScheduler:
    """Warmup-Stable-Decay learning rate schedule supporting branch-and-decay checkpoints."""

    def __init__(
        self,
        max_lr: float,
        min_lr: float,
        warmup_steps: int,
        stable_steps: int,
        decay_steps: int,
        decay_shape: DecayShape = "1-sqrt",
    ) -> None:
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.stable_steps = stable_steps
        self.decay_steps = decay_steps
        self.decay_shape = decay_shape

    def get_lr(self, step: int) -> float:
        raise NotImplementedError("Implement WSDScheduler.get_lr in Week 4 (S07).")
