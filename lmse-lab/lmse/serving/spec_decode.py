"""W10 S20: Lossless Speculative Decoding via Modified Rejection Sampling."""
from __future__ import annotations

import torch


def modified_rejection_sample(
    p_target: torch.Tensor,
    q_draft: torch.Tensor,
    draft_token: int,
    u: float,
) -> tuple[bool, int]:
    """Single-step lossless rejection sampling.

    Accepts draft_token if u < min(1, p_target[draft_token] / q_draft[draft_token]);
    otherwise resamples from norm(max(0, p_target - q_draft)).
    """
    raise NotImplementedError("Implement in Week 10 Session 20 (lmse/serving/spec_decode.py)")
