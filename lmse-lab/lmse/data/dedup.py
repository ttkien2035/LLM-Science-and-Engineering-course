"""W3 S05: Document Deduplication, MinHash/LSH & Contamination Audit."""
from __future__ import annotations


def lsh_collision_prob(jaccard: float, bands: int, rows: int) -> float:
    """Theoretical LSH S-curve: P(match >= 1 band) = 1 - (1 - J^r)^b."""
    return 1.0 - (1.0 - (jaccard ** rows)) ** bands


def minhash_lsh_dedup(
    docs: list[str],
    num_perm: int = 128,
    bands: int = 16,
    rows: int = 8,
    jaccard_thresh: float = 0.8,
) -> list[int]:
    """Return surviving document indices after verified MinHash/LSH deduplication."""
    raise NotImplementedError("Implement in Week 3 Session 05 (lmse/data/dedup.py)")
