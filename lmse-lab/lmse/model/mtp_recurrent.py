"""Week 21 (S34): Multi-Token Prediction (MTP) & Latent Recurrent-Depth Blocks."""
from __future__ import annotations

from typing import List
import torch
import torch.nn as nn


class MultiTokenPredictionHead(nn.Module):
    """DeepSeek-V3 style sequential MTP module predicting t+1..t+k tokens."""

    def __init__(self, d_model: int, vocab_size: int, depth_k: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.depth_k = depth_k
        raise NotImplementedError("Implement MultiTokenPredictionHead in Week 21 (S34).")

    def forward(
        self, hidden_states: torch.Tensor, future_embeds: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        raise NotImplementedError("Implement MultiTokenPredictionHead.forward in Week 21 (S34).")


class RecurrentDepthBlock(nn.Module):
    """Prelude -> R-looped Recurrent Core (test-time scalable) -> Coda."""

    def __init__(self, core: nn.Module, coda: nn.Module, concat_in: bool = False) -> None:
        super().__init__()
        self.core = core
        self.coda = coda
        self.concat_in = concat_in

    def forward(self, e_input: torch.Tensor, n_loops: int = 4) -> torch.Tensor:
        raise NotImplementedError("Implement RecurrentDepthBlock.forward in Week 21 (S34).")
