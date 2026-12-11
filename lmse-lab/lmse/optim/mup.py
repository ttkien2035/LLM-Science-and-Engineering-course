"""Week 6 (S12): Maximal Update Parametrization (μP) & Coordinate Checks."""
from __future__ import annotations

from typing import Dict, List, Sequence
import torch.nn as nn


def apply_mup_init_and_param_groups(
    model: nn.Module,
    d_base: int,
    base_lr: float,
    base_wd: float = 0.1,
) -> List[Dict]:
    """Apply μP init stds and per-layer width-scaled LR/WD param groups."""
    raise NotImplementedError("Implement apply_mup_init_and_param_groups in Week 6 (S12).")


def run_coordinate_check(
    widths: Sequence[int] = (128, 256, 512, 1024),
    steps: int = 10,
) -> Dict[str, Dict[int, List[float]]]:
    """Measure mean |h_l| and |Delta h_l| across widths to verify width-invariant μP."""
    raise NotImplementedError("Implement run_coordinate_check in Week 6 (S12).")
