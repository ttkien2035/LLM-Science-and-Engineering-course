"""Week 10 (S17): Bucketed DDP & Mini-ZeRO-1 / Mini-FSDP (gloo + nccl)."""
from __future__ import annotations

from typing import Iterable
import torch
import torch.nn as nn


class BucketedDDP(nn.Module):
    """Data-Parallel wrapper overlapping backward compute with bucketed all-reduce."""

    def __init__(self, module: nn.Module, bucket_size_mb: float = 25.0) -> None:
        super().__init__()
        self.module = module
        self.bucket_size_mb = bucket_size_mb
        raise NotImplementedError("Implement BucketedDDP in Week 10 (S17).")

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class MiniZero1Optimizer:
    """Shards optimizer states across ranks via reduce_scatter + all_gather."""

    def __init__(self, params: Iterable[nn.Parameter], optimizer_cls, **optim_kwargs) -> None:
        self.params = list(params)
        self.optimizer_cls = optimizer_cls
        self.optim_kwargs = optim_kwargs
        raise NotImplementedError("Implement MiniZero1Optimizer in Week 10 (S17).")

    def step(self) -> None:
        raise NotImplementedError("Implement MiniZero1Optimizer.step in Week 10 (S17).")

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None
