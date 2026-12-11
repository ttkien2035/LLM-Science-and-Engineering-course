"""Week 7 (S13): Mechanistic Interpretability — HookedLMSE, Logit Lens & Activation Patching."""
from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn


def prefix_matching_score(attn_probs: torch.Tensor, offset: int) -> torch.Tensor:
    """Measure induction-head attention mass from query i onto key (i - offset + 1)."""
    raise NotImplementedError("Implement prefix_matching_score in Week 7 (S13).")


class HookedLMSE:
    """Non-invasive PyTorch hook wrapper around `LMSE-120M-Base`."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @torch.no_grad()
    def logit_lens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Project each layer's residual stream through final RMSNorm + unembedding."""
        raise NotImplementedError("Implement HookedLMSE.logit_lens in Week 7 (S13).")

    @torch.no_grad()
    def induction_head_scores(
        self, random_repeat_batch: torch.Tensor, offset: int
    ) -> torch.Tensor:
        """Return `(n_layers, n_heads)` induction scores on `[R, R]` synthetic sequences."""
        raise NotImplementedError("Implement HookedLMSE.induction_head_scores in Week 7 (S13).")

    @torch.no_grad()
    def activation_patching(
        self,
        clean_tokens: torch.Tensor,
        corrupt_tokens: torch.Tensor,
        target_pos: int,
        pos_token: int,
        neg_token: int,
    ) -> Dict[Tuple[int, int], float]:
        """Patch clean activations into corrupted run and measure logit-diff recovery."""
        raise NotImplementedError("Implement HookedLMSE.activation_patching in Week 7 (S13).")
