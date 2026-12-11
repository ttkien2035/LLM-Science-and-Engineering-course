"""Starter pytest skeleton documenting mathematical & systems invariants across Weeks 1–17."""

import math
import pytest
import torch
import torch.nn.functional as F

from lmse.model.interfaces import LMConfig, SequenceMixer


def test_lm_config_qwen_compatibility():
    cfg = LMConfig()
    assert cfg.num_attention_heads % cfg.num_key_value_heads == 0
    assert issubclass(SequenceMixer, torch.nn.Module)


def test_softmax_shift_invariance_baseline():
    """W1 S01: Cross-entropy must remain invariant under large uniform logit shifts."""
    logits = torch.tensor([[3.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64).log().clamp(min=-20)
    targets = torch.tensor([0, 1])
    base = F.cross_entropy(logits, targets, reduction="none")
    shifted = F.cross_entropy(logits + 1000.0, targets, reduction="none")
    torch.testing.assert_close(base, shifted)


@pytest.mark.skip(reason="Implement in W2 S03 (lmse/model/attention.py)")
def test_causal_mask_future_token_invariance():
    """Perturbing token T-1 must produce exact 0.0 diff on logits at positions < T-1."""


@pytest.mark.skip(reason="Implement in W2 S04 (lmse/model/transformer.py)")
def test_rope_norm_and_shift_invariance():
    """RoPE must preserve ||R_m q||_2 == ||q||_2 and relative dot products <R_{m+c}q, R_{n+c}k>."""


@pytest.mark.skip(reason="Implement in W10 S19 (lmse/model/hf_bridge.py)")
def test_hf_bridge_logit_equivalence():
    """Loaded Qwen-Base weights inside lmse/model/ must match HF logits within < 1e-4 (FP32)."""


@pytest.mark.skip(reason="Implement in W10 S20 (lmse/serving/spec_decode.py)")
def test_speculative_decoding_distribution_parity():
    """Chi-squared test at T=1.0 confirming SpecDec matches exact target distribution p(x)."""
