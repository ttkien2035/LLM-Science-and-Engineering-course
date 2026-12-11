"""Week 19 (S30): Multi-Turn Agentic GRPO with Observation Masking (`ckpt_agent`)."""
from __future__ import annotations

from typing import Dict, List
import torch


def trajectory_reward(
    outcome: float, turns: int, max_turns: int, format_ok: bool
) -> float:
    """Success-gated efficiency reward: never penalize turns when outcome == 0."""
    raise NotImplementedError("Implement trajectory_reward in Week 19 (S30).")


def build_action_mask(
    token_ids: List[int], observation_spans: List[tuple[int, int]]
) -> torch.Tensor:
    """Return binary mask: 1 on model thoughts/actions, strictly 0 on tool observations."""
    raise NotImplementedError("Implement build_action_mask in Week 19 (S30).")


class MultiTurnGRPOTrainer:
    """Trains `ckpt_agent` via multi-turn prefix-shared rollouts and strict action masking."""

    def __init__(self, model, ref_model, env, serving_engine) -> None:
        self.model = model
        self.ref_model = ref_model
        self.env = env
        self.serving_engine = serving_engine

    def train_step(self, tasks: List[Dict], group_size: int = 8) -> Dict[str, float]:
        raise NotImplementedError("Implement MultiTurnGRPOTrainer.train_step in Week 19 (S30).")
