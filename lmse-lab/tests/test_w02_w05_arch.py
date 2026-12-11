"""Auto-graded mathematical invariant tests for Weeks 2 & 5 (Attention, RoPE, MLA, MoE)."""

import math
import torch

from lmse.model.attention import CausalSelfAttention, RMSNorm, apply_rope_split_half
from lmse.model.interfaces import LMConfig
from lmse.model.mla import MultiHeadLatentAttention
from lmse.model.moe import SparseMoELayer


def test_rmsnorm_fp32_scale_invariance():
    """S03: RMSNorm(c * x) == RMSNorm(x) for positive scalar c (up to eps)."""
    norm = RMSNorm(dim=64, eps=1e-6)
    x = torch.randn(2, 8, 64)
    y1 = norm(x)
    y2 = norm(10.0 * x)
    torch.testing.assert_close(y1, y2, atol=1e-4, rtol=1e-4)


def test_causal_attention_future_token_invariance():
    """S03: Perturbing token T-1 must yield EXACT 0.0 diff on all positions t < T-1."""
    torch.manual_seed(0)
    cfg = LMConfig(hidden_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=32)
    attn = CausalSelfAttention(cfg).eval()
    x1 = torch.randn(2, 10, 128)
    x2 = x1.clone()
    x2[:, -1, :] = torch.randn(2, 128) * 50.0
    pos = torch.arange(10).unsqueeze(0).expand(2, -1)

    with torch.no_grad():
        o1, _ = attn(x1, pos)
        o2, _ = attn(x2, pos)
    assert torch.max(torch.abs(o1[:, :-1] - o2[:, :-1])).item() == 0.0


def test_rope_norm_preservation_and_relative_shift_invariance():
    """S04: RoPE preserves L2 norm and satisfies <R_{m+c}q, R_{n+c}k> == <R_m q, R_n k>."""
    torch.manual_seed(7)
    d = 32
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2).float() / d))
    q = torch.randn(1, 2, 1, d)
    k = torch.randn(1, 2, 1, d)

    def rot(x, pos_val):
        angles = torch.tensor([[[[pos_val]]]], dtype=torch.float32) * inv_freq
        return apply_rope_split_half(x, angles.cos(), angles.sin())

    qm, kn = rot(q, 3.0), rot(k, 11.0)
    torch.testing.assert_close(qm.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=1e-5)

    qm_s, kn_s = rot(q, 103.0), rot(k, 111.0)
    dot1 = (qm * kn).sum(dim=-1)
    dot2 = (qm_s * kn_s).sum(dim=-1)
    torch.testing.assert_close(dot1, dot2, atol=1e-4, rtol=1e-4)


def test_mla_materialized_vs_absorbed_equivalence():
    """S09: Absorbed MLA decode caching only (c_kv, k_rope) must match materialized prefill."""
    torch.manual_seed(1)
    cfg = LMConfig(
        hidden_size=128, num_attention_heads=4, num_key_value_heads=4,
        head_dim=32, mla_kv_lora_rank=32, mla_rope_head_dim=16, mixer_type="mla",
    )
    mla = MultiHeadLatentAttention(cfg).eval()
    x = torch.randn(1, 8, 128)
    pos = torch.arange(8).unsqueeze(0)
    with torch.no_grad():
        out_mat, _ = mla(x, pos, use_absorption=False)
        out_abs, _ = mla(x, pos, use_absorption=True)
    torch.testing.assert_close(out_mat, out_abs, atol=1e-4, rtol=1e-4)


def test_moe_aux_free_bias_direction():
    """S10: Overloaded experts decrease bias; underloaded experts increase bias."""
    cfg = LMConfig(hidden_size=64, intermediate_size=128, num_experts=4, num_experts_per_tok=2, num_shared_experts=1)
    moe = SparseMoELayer(cfg, balance_mode="aux_free")
    counts = torch.tensor([100.0, 20.0, 50.0, 30.0])  # mean = 50.0
    moe.update_load_bias(counts, gamma=0.01)
    assert moe.expert_bias[0] < 0.0
    assert moe.expert_bias[1] > 0.0
    assert abs(moe.expert_bias[2].item()) < 1e-6
    assert moe.expert_bias[3] > 0.0
