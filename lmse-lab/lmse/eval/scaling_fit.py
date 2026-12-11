"""Week 6 (S11): Exact FLOP Accounting, IsoFLOPs Parabolas & Chinchilla Scaling Fit."""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from lmse.model.interfaces import LMConfig


def count_exact_flops(cfg: LMConfig, seq_len: int, include_embeddings: bool = False) -> int:
    """Compute exact forward+backward FLOPs per token (including O(L^2) attention)."""
    raise NotImplementedError("Implement count_exact_flops in Week 6 (S11).")


def fit_isoflops_parabolas(
    runs: List[Dict[str, float]]
) -> Dict[float, Dict[str, float]]:
    """Fit quadratic loss(log N) per IsoFLOPs compute budget C and extract N_opt(C)."""
    raise NotImplementedError("Implement fit_isoflops_parabolas in Week 6 (S11).")


def fit_chinchilla_parametric(
    N: np.ndarray,
    D: np.ndarray,
    L: np.ndarray,
    n_bootstrap: int = 200,
) -> Tuple[Dict[str, float], Dict[str, Tuple[float, float]]]:
    """Fit L(N, D) = E + A/N^alpha + B/D^beta via Huber loss in log-space with 95% CIs."""
    raise NotImplementedError("Implement fit_chinchilla_parametric in Week 6 (S11).")
