"""W15 S29–S30: Multi-Turn Sandboxed AgentEnv & Observation-Token Span Masking."""
from __future__ import annotations


def build_action_mask_from_spans(
    token_ids: list[int],
    obs_token_spans: list[tuple[int, int]],
    prompt_len: int,
) -> list[int]:
    """Return 0/1 mask with 0 on prompt & all environment <obs> spans, 1 on agent actions."""
    raise NotImplementedError("Implement in Week 15 Session 29 (lmse/agent_rl/env.py)")


def success_gated_agent_reward(
    outcome: float, turns: int, max_turns: int, format_ok: bool
) -> float:
    """Reward task success with efficiency bonus ONLY when outcome > 0 (anti-lazy-collapse)."""
    raise NotImplementedError("Implement in Week 15 Session 30 (lmse/agent_rl/env.py)")
