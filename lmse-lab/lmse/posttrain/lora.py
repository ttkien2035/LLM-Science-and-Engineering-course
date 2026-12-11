"""Week 13 (S22): LoRA & DoRA Subspace Adapters for `lmse/model/`."""
from __future__ import annotations

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper with zero-init B and clean `merge_and_unload()`."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        raise NotImplementedError("Implement LoRALinear.__init__ in Week 13 (S22).")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement LoRALinear.forward in Week 13 (S22).")

    @torch.no_grad()
    def merge_and_unload(self) -> nn.Linear:
        raise NotImplementedError("Implement LoRALinear.merge_and_unload in Week 13 (S22).")


class DoRALinear(nn.Module):
    """Weight-Decomposed Low-Rank Adaptation (magnitude m + directional update)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.m = nn.Parameter(base.weight.detach().norm(p=2, dim=1, keepdim=True).clone())
        raise NotImplementedError("Implement DoRALinear.__init__ in Week 13 (S22).")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement DoRALinear.forward in Week 13 (S22).")
