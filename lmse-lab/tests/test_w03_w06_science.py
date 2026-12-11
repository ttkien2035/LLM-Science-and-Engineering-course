"""Auto-graded mathematical invariant tests for Weeks 3–6 (Dedup LSH & Muon Newton-Schulz)."""

import math
import torch

from lmse.data.dedup import lsh_collision_prob, minhash_lsh_dedup
from lmse.optim.muon import zeropower_via_newtonschulz5


def test_lsh_s_curve_inflection():
    """Baseline math invariant: b=10, r=10 suppresses J=0.5 (<1%) while catching J=0.9 (>98%)."""
    p_low = lsh_collision_prob(0.5, bands=10, rows=10)
    p_high = lsh_collision_prob(0.9, bands=10, rows=10)
    assert p_low < 0.015
    assert p_high > 0.98


def test_minhash_lsh_dedup_idempotence():
    """S05: Near-duplicate collapses cleanly and running dedup twice is idempotent."""
    docs = [
        "the quick brown fox jumps over the lazy dog in the quiet morning forest",
        "the quick brown fox jumps over the lazy dog in the quiet morning woods",
        "quantum chromodynamics describes strong nuclear interactions between quarks and gluons",
    ]
    keep1 = minhash_lsh_dedup(docs, num_perm=128, bands=16, rows=8, jaccard_thresh=0.6)
    assert len(keep1) == 2
    sub = [docs[i] for i in keep1]
    keep2 = minhash_lsh_dedup(sub, num_perm=128, bands=16, rows=8, jaccard_thresh=0.6)
    assert len(keep2) == len(keep1)


def test_muon_newton_schulz_polar_alignment_and_conditioning():
    """S08: Newton-Schulz polar factor aligns with G (<X, G> > 0) and compresses singular spectrum."""
    torch.manual_seed(0)
    U, _ = torch.linalg.qr(torch.randn(64, 32))
    V, _ = torch.linalg.qr(torch.randn(32, 32))
    s_in = torch.linspace(10.0, 0.1, 32)  # condition number 100
    G = U @ torch.diag(s_in) @ V.T

    X = zeropower_via_newtonschulz5(G, steps=5).float()
    assert torch.isfinite(X).all()
    assert (X * G).sum().item() > 0.0
    sv = torch.linalg.svdvals(X)
    assert sv.min().item() > 0.55 and sv.max().item() < 1.35
