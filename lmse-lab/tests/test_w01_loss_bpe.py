"""Auto-graded mathematical invariant tests for Week 1 (S01 Loss/Z-Loss & S02 Byte-BPE)."""

import math
import pytest
import torch

from lmse.model.loss import stable_cross_entropy_with_z_loss
from lmse.tokenizer.bpe import ByteBPETokenizer, bits_per_byte


def test_bpb_tokenizer_invariance_math():
    """Baseline math invariant: fewer tokens at higher per-token loss can still yield lower BPB."""
    bpb_a = bits_per_byte(total_nll_nats=450 * 1.40, raw_utf8_bytes=1000)
    bpb_b = bits_per_byte(total_nll_nats=280 * 1.95, raw_utf8_bytes=1000)
    assert bpb_b < bpb_a
    assert math.isclose(bpb_a, 630.0 / (1000 * math.log(2)), rel_tol=1e-9)


def test_ce_shift_invariance_and_z_loss_gauge():
    """S01: CE must be shift-invariant under +1000 shift; z-loss must break the shift gauge."""
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 16, dtype=torch.float32)
    targets = torch.randint(0, 16, (2, 5))
    mask = torch.ones(2, 5, dtype=torch.bool)

    loss0, m0 = stable_cross_entropy_with_z_loss(logits, targets, mask, z_loss_coef=0.0)
    loss1, m1 = stable_cross_entropy_with_z_loss(logits + 1000.0, targets, mask, z_loss_coef=0.0)
    assert torch.isfinite(loss1)
    torch.testing.assert_close(loss0, loss1, atol=1e-5, rtol=1e-5)

    _, mz0 = stable_cross_entropy_with_z_loss(logits, targets, mask, z_loss_coef=1e-4)
    _, mz1 = stable_cross_entropy_with_z_loss(logits + 10.0, targets, mask, z_loss_coef=1e-4)
    assert mz1["z_loss"] > mz0["z_loss"]


def test_ce_fp64_finite_difference_gradient():
    """S01: Autograd logit gradient must match central FP64 finite differences < 1e-6."""
    torch.manual_seed(42)
    logits = torch.randn(1, 3, 7, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[2, 5, 0]])
    mask = torch.tensor([[True, True, False]])

    loss, _ = stable_cross_entropy_with_z_loss(logits, targets, mask, z_loss_coef=1e-4)
    loss.backward()
    grad_auto = logits.grad.clone()

    eps = 1e-6
    with torch.no_grad():
        for t in range(3):
            for v in range(7):
                lp = logits.detach().clone()
                lm = logits.detach().clone()
                lp[0, t, v] += eps
                lm[0, t, v] -= eps
                fp, _ = stable_cross_entropy_with_z_loss(lp, targets, mask, z_loss_coef=1e-4)
                fm, _ = stable_cross_entropy_with_z_loss(lm, targets, mask, z_loss_coef=1e-4)
                fd = (fp - fm) / (2 * eps)
                assert abs(grad_auto[0, t, v].item() - fd.item()) < 1e-6


def test_bpe_unicode_vietnamese_emoji_roundtrip_and_special_tokens():
    """S02: Lossless round-trip on Vietnamese diacritics, emoji ZWJ, whitespace & special tokens."""
    tok = ByteBPETokenizer(special_tokens=["<|endoftext|>"])
    corpus = [
        "Xin chào thế giới! Large Model Science & Engineering 🌊🤖<|endoftext|>",
        "    def attn(q, k, v): return q @ k.T  # Vietnamese: Tiếng Việt có dấu\n",
    ] * 10
    tok.train(corpus, vocab_size=300)
    sample = "Tiếng Việt + Python 3.12 + 🌊<|endoftext|>  spaces  "
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample
