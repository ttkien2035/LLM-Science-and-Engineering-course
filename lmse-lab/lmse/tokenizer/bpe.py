"""W1 S02: Byte-Level BPE Tokenizer & Bits-per-Byte metric."""
from __future__ import annotations

import math
from typing import Iterable


def bits_per_byte(total_nll_nats: float, raw_utf8_bytes: int) -> float:
    """Tokenizer-invariant Bits-per-Byte (BPB) metric."""
    if raw_utf8_bytes <= 0:
        raise ValueError("raw_utf8_bytes must be positive")
    return total_nll_nats / (raw_utf8_bytes * math.log(2.0))


class ByteBPETokenizer:
    """Byte-level BPE with regex pre-tokenization and isolated special tokens."""

    def __init__(self, special_tokens: list[str] | None = None) -> None:
        self.special_tokens = list(special_tokens or [])
        self.merges: list[tuple[bytes, bytes]] = []
        self.vocab: dict[int, bytes] = {}

    def train(self, corpus: Iterable[str], vocab_size: int) -> None:
        raise NotImplementedError("Implement in Week 1 Session 02 (lmse/tokenizer/bpe.py)")

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError("Implement in Week 1 Session 02 (lmse/tokenizer/bpe.py)")

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError("Implement in Week 1 Session 02 (lmse/tokenizer/bpe.py)")
