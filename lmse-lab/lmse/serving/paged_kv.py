"""W10 S19: PagedAttention BlockManager with Copy-on-Write Prefix Sharing."""
from __future__ import annotations


class BlockManager:
    """Virtual-to-physical KV-cache page allocator supporting CoW prefix sharing."""

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size

    def allocate(self, seq_id: int, num_tokens: int) -> list[int]:
        raise NotImplementedError("Implement in Week 10 Session 19 (lmse/serving/paged_kv.py)")

    def fork_prefix(self, parent_seq_id: int, child_seq_id: int) -> list[int]:
        """Share full parent blocks via reference counting (Copy-on-Write)."""
        raise NotImplementedError("Implement in Week 10 Session 19 (lmse/serving/paged_kv.py)")

    def free(self, seq_id: int) -> None:
        raise NotImplementedError("Implement in Week 10 Session 19 (lmse/serving/paged_kv.py)")
