"""Week 12 (S19): Strategic Bridge — Load Qwen2.5/Qwen3 Base Weights into `lmse/model/`.

Maps HuggingFace safetensors keys directly into `lmse.model.transformer.TransformerLM`
so Act II (Serving, SFT, DPO, GRPO, Agent RL) runs on your own codebase.
"""
from __future__ import annotations

from typing import Dict
import torch

from lmse.model.transformer import TransformerLM


def map_qwen_state_dict(hf_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Translate HuggingFace Qwen2.5/Qwen3 state_dict keys to `TransformerLM` keys."""
    raise NotImplementedError("Implement map_qwen_state_dict in Week 12 (S19).")


def load_qwen_into_lmse(hf_repo_id: str, lmse_model: TransformerLM) -> None:
    """Load Qwen Base weights with 0 missing / 0 unexpected keys and verify logit parity."""
    raise NotImplementedError("Implement load_qwen_into_lmse in Week 12 (S19).")
