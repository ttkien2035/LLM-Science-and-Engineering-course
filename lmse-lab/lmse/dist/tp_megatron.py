"""Week 11 (S18): Megatron-LM Column/Row Tensor Parallelism."""
from __future__ import annotations

import torch
import torch.nn as nn


class ColumnParallelLinear(nn.Module):
    """Broadcast input in forward; all-reduce dX in backward."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        tp_group=None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tp_group = tp_group
        raise NotImplementedError("Implement ColumnParallelLinear in Week 11 (S18).")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement ColumnParallelLinear.forward in Week 11 (S18).")


class RowParallelLinear(nn.Module):
    """Local matmul on sharded input followed by forward all-reduce across TP group."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        tp_group=None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tp_group = tp_group
        raise NotImplementedError("Implement RowParallelLinear in Week 11 (S18).")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement RowParallelLinear.forward in Week 11 (S18).")
