"""Week 12 (S19 Companion): Groupwise INT8/INT4 & Activation-Aware Weight Quantization (AWQ)."""
from __future__ import annotations

import torch
import torch.nn as nn


def quantize_groupwise_int4(
    weight: torch.Tensor, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric groupwise INT4 quantization returning `(qweight, scales, zeros)`."""
    raise NotImplementedError("Implement quantize_groupwise_int4 in Week 12 (S19).")


class AWQLinear(nn.Module):
    """Activation-aware per-channel scaled INT4 linear layer."""

    def __init__(self, in_features: int, out_features: int, group_size: int = 128) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, calib_activations: torch.Tensor, group_size: int = 128
    ) -> "AWQLinear":
        raise NotImplementedError("Implement AWQLinear.from_linear in Week 12 (S19).")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement AWQLinear.forward in Week 12 (S19).")
