"""Week 7 (S14): Grokking on Modular Arithmetic & TopK Sparse Autoencoders (SAEs)."""
from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn


def grokking_mod_add(
    p: int = 97,
    train_frac: float = 0.3,
    weight_decay: float = 1.0,
    steps: int = 10000,
) -> Dict[str, list]:
    """Reproduce delayed generalization (grokking) on (a + b) mod p and log Fourier metrics."""
    raise NotImplementedError("Implement grokking_mod_add in Week 7 (S14).")


class TopKSAE(nn.Module):
    """Top-K Sparse Autoencoder with unit-norm decoder columns and dead-latent AuxK loss."""

    def __init__(self, d_in: int = 768, n_latents: int = 6144, k: int = 32) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_latents = n_latents
        self.k = k
        self.W_enc = nn.Parameter(torch.empty(d_in, n_latents))
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.W_dec = nn.Parameter(torch.empty(n_latents, d_in))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        raise NotImplementedError("Implement TopKSAE.normalize_decoder_ in Week 7 (S14).")

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement TopKSAE.encode in Week 7 (S14).")

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(h_hat, latents, loss)`."""
        raise NotImplementedError("Implement TopKSAE.forward in Week 7 (S14).")
