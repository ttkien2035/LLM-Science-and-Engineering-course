"""Week 17 (S28): Monte-Carlo Process Reward Models (PRM) & Iso-FLOP Test-Time Search."""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple
import torch
import torch.nn as nn


def generate_mc_step_labels(
    gen_fn: Callable,
    verifier_fn: Callable[[str], bool],
    prompts: List[str],
    num_rollouts_m: int = 4,
) -> List[Dict]:
    """Estimate step-level correctness targets via M Monte-Carlo completions per prefix."""
    raise NotImplementedError("Implement generate_mc_step_labels in Week 17 (S28).")


class ProcessRewardModel(nn.Module):
    """Step-boundary PRM predicting P(final_correct | prompt, steps_1..t)."""

    def __init__(self, backbone: nn.Module, d_model: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.step_head = nn.Linear(d_model, 1)

    def score_steps(self, input_ids: torch.Tensor, step_positions: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement ProcessRewardModel.score_steps in Week 17 (S28).")


def step_beam_search(
    gen_fn: Callable,
    prm: ProcessRewardModel,
    prompt: str,
    beam_width: int = 4,
    branch_factor: int = 4,
    max_steps: int = 8,
) -> Tuple[str, int]:
    """Run PRM-guided beam search returning `(best_solution, total_tokens_spent)`."""
    raise NotImplementedError("Implement step_beam_search in Week 17 (S28).")
