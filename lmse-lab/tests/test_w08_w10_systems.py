"""Auto-graded mathematical invariant tests for Weeks 8–10 (FlashAttn Math, PagedKV, SpecDec)."""

import torch

from lmse.serving.paged_kv import BlockManager
from lmse.serving.spec_decode import modified_rejection_sample


def test_flashattention_backward_D_identity():
    """S16 baseline algebra invariant: sum_k P_ik dP_ik == rowsum(dO_i * O_i)."""
    torch.manual_seed(0)
    S = torch.randn(4, 16, 16, dtype=torch.float64)
    P = torch.softmax(S, dim=-1)
    V = torch.randn(4, 16, 32, dtype=torch.float64)
    O = P @ V
    dO = torch.randn_like(O)
    dP = dO @ V.transpose(-1, -2)
    lhs = (P * dP).sum(dim=-1)
    rhs = (dO * O).sum(dim=-1)
    torch.testing.assert_close(lhs, rhs, atol=1e-12, rtol=1e-12)


def test_paged_kv_cow_prefix_sharing_and_refcount():
    """S19: Forking shares physical prefix blocks; freeing parent keeps child blocks alive."""
    bm = BlockManager(num_blocks=16, block_size=4)
    p_blocks = bm.allocate(seq_id=1, num_tokens=8)  # 2 full blocks
    c_blocks = bm.fork_prefix(parent_seq_id=1, child_seq_id=2)
    assert c_blocks == p_blocks
    bm.free(seq_id=1)
    # Child's blocks must still be reserved (not returned to free pool prematurely)
    other_blocks = bm.allocate(seq_id=3, num_tokens=8)
    assert set(other_blocks).isdisjoint(set(c_blocks))
    bm.free(seq_id=2)
    bm.free(seq_id=3)


def test_speculative_decoding_lossless_distribution_parity():
    """S20: Modified rejection sampling must match exact target distribution p(x) in expectation."""
    torch.manual_seed(123)
    p = torch.tensor([0.50, 0.30, 0.15, 0.05], dtype=torch.float64)
    q = torch.tensor([0.20, 0.50, 0.20, 0.10], dtype=torch.float64)
    n_trials = 10000
    counts = torch.zeros(4, dtype=torch.float64)
    draft_draws = torch.multinomial(q, n_trials, replacement=True)
    us = torch.rand(n_trials, dtype=torch.float64)
    for tok, u in zip(draft_draws.tolist(), us.tolist()):
        _, emitted = modified_rejection_sample(p, q, tok, u)
        counts[emitted] += 1
    empirical = counts / n_trials
    torch.testing.assert_close(empirical, p, atol=0.02, rtol=0.0)
