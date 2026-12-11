"""Auto-graded mathematical invariant tests for Weeks 11–17 (SFT, DPO, GRPO, pass@k, Agent RL, DeltaNet)."""

import math
import torch

from lmse.agent_rl.env import build_action_mask_from_spans, success_gated_agent_reward
from lmse.eval.reasoning_eval import unbiased_pass_at_k
from lmse.model.deltanet_ttt import gated_deltanet_step
from lmse.posttrain.dpo import dpo_loss
from lmse.posttrain.grpo import grpo_dapo_loss, schulman_k3_kl
from lmse.posttrain.sft import build_packed_attention_mask, build_packed_position_ids


def test_packed_sft_block_diagonal_mask_and_rope_reset():
    """S21: Packed docs must never cross-attend and position_ids must reset to 0 per doc."""
    doc_ids = torch.tensor([[0, 0, 0, 1, 1, -1]])
    mask = build_packed_attention_mask(doc_ids)
    assert mask.shape == (1, 6, 6)
    # Doc 1 (index 3,4) must NOT attend to Doc 0 (index 0,1,2)
    assert not mask[0, 3, :3].any()
    assert not mask[0, 4, :3].any()
    assert mask[0, 4, 3].item() is True
    # Pad (index 5) isolated
    assert not mask[0, 5, :].any()

    pos = build_packed_position_ids(doc_ids)
    assert pos.tolist() == [[0, 1, 2, 0, 1, 0]]


def test_dpo_ln2_identity_and_swap_antisymmetry():
    """S24: When policy == ref, DPO loss == ln(2) and swapping pairs flips margin sign."""
    ref_w = torch.tensor([-12.0, -8.5])
    ref_l = torch.tensor([-14.0, -9.0])
    loss_init, m_init = dpo_loss(ref_w, ref_l, ref_w, ref_l, beta=0.1)
    assert math.isclose(loss_init.item(), math.log(2.0), rel_tol=1e-5)
    assert torch.allclose(m_init["margin"], torch.zeros_like(ref_w), atol=1e-6)

    pi_w = torch.tensor([-10.0, -8.0])
    pi_l = torch.tensor([-16.0, -11.0])
    _, m1 = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1)
    _, m2 = dpo_loss(pi_l, pi_w, ref_l, ref_w, beta=0.1)
    torch.testing.assert_close(m1["margin"], -m2["margin"], atol=1e-6, rtol=1e-6)


def test_schulman_k3_nonnegativity_and_grpo_zero_std_guard():
    """S25–S26: k3 >= 0 pointwise; all-equal reward group yields 0 gradient (no NaN)."""
    logp = torch.linspace(-5.0, -0.1, 20, requires_grad=True)
    ref = torch.linspace(-0.2, -4.5, 20)
    k3 = schulman_k3_kl(logp, ref)
    assert (k3 >= -1e-6).all()

    # All-zero reward group must produce finite loss & zero policy-gradient contribution
    lp = torch.randn(4, 6, requires_grad=True)
    old_lp = lp.detach().clone()
    ref_lp = lp.detach().clone()
    rewards = torch.zeros(4)
    mask = torch.ones(4, 6)
    loss, _ = grpo_dapo_loss(lp, old_lp, ref_lp, rewards, mask, beta=0.0, normalize_std=True)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(lp.grad).all()
    assert lp.grad.abs().max().item() == 0.0


def test_unbiased_pass_at_k_exact_identities():
    """S27: Exact boundary identities and combinatorial match for n=20, c=4, k=5."""
    assert unbiased_pass_at_k(20, 0, 5) == 0.0
    assert unbiased_pass_at_k(20, 20, 5) == 1.0
    assert math.isclose(unbiased_pass_at_k(20, 4, 1), 0.2, rel_tol=1e-9)
    expected = 1.0 - (16 * 15 * 14 * 13 * 12) / (20 * 19 * 18 * 17 * 16)
    assert math.isclose(unbiased_pass_at_k(20, 4, 5), expected, rel_tol=1e-7)


def test_agent_observation_mask_and_anti_lazy_collapse_reward():
    """S29–S30: Prompt and <obs> spans must be masked 0; failed runs must not get negative turn penalty."""
    mask = build_action_mask_from_spans(list(range(12)), obs_token_spans=[(5, 8)], prompt_len=3)
    assert mask == [0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1]
    r_fail_1 = success_gated_agent_reward(0.0, turns=1, max_turns=5, format_ok=True)
    r_fail_4 = success_gated_agent_reward(0.0, turns=4, max_turns=5, format_ok=True)
    r_win_2 = success_gated_agent_reward(1.0, turns=2, max_turns=5, format_ok=True)
    r_win_4 = success_gated_agent_reward(1.0, turns=4, max_turns=5, format_ok=True)
    assert r_fail_1 == r_fail_4
    assert r_win_2 > r_win_4 > r_fail_1


def test_gated_deltanet_selective_overwrite():
    """S33: Writing k->v1 then overwriting k->v2 with alpha=1, beta=1 must return exact v2."""
    S0 = torch.zeros(2, 2)
    k = torch.tensor([1.0, 0.0])
    v1 = torch.tensor([5.0, 0.0])
    v2 = torch.tensor([9.0, 0.0])
    one = torch.tensor(1.0)
    S1, o1 = gated_deltanet_step(S0, k, v1, k, alpha_t=one, beta_t=one)
    torch.testing.assert_close(o1, v1, atol=1e-5, rtol=1e-5)
    S2, o2 = gated_deltanet_step(S1, k, v2, k, alpha_t=one, beta_t=one)
    torch.testing.assert_close(o2, v2, atol=1e-5, rtol=1e-5)
