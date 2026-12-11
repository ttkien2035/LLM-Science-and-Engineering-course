"""W4 S08: Muon Matrix Steepest Descent via 5-Step Newton-Schulz Orthogonalization."""
from __future__ import annotations

import torch


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute approximate polar factor UV^T of 2D gradient/momentum matrix G."""
    raise NotImplementedError("Implement in Week 4 Session 08 (lmse/optim/muon.py)")
