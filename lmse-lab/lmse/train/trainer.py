"""Week 4 (S07–S08): Resumable Pretraining Loop & Loss-Spike Forensics (`trainer_v1`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple
import torch
import torch.nn as nn


@dataclass
class TrainConfig:
    total_steps: int = 2000
    batch_size: int = 16
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    z_loss_coef: float = 1e-4
    seed: int = 42
    checkpoint_dir: str = "checkpoints/act1"


def save_resumable_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    mixer_state: Dict[str, Any],
    step: int,
) -> None:
    """Persist model, optimizer, data-cursor, and PyTorch/CUDA RNG state atomically."""
    raise NotImplementedError("Implement save_resumable_checkpoint in Week 4 (S07–S08).")


def load_resumable_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> Tuple[int, Dict[str, Any]]:
    raise NotImplementedError("Implement load_resumable_checkpoint in Week 4 (S07–S08).")
