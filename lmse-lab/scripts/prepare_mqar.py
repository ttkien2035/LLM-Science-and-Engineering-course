#!/usr/bin/env python3
"""Generate deterministic Multi-Query Associative Recall (MQAR) JSONL splits.

Used in Weeks 2, 5, and 21 to benchmark Attention vs MLA vs Gated DeltaNet/TTT
without external dataset downloads.

Usage:
    python scripts/prepare_mqar.py --out data/mqar --train 4000 --val 500 --seq-len 128 --kv-pairs 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List


def make_example(
    rng: random.Random,
    vocab_size: int,
    kv_pairs: int,
    num_queries: int,
    seq_len: int,
) -> Dict:
    # Reserve token 0=PAD, 1=SEP, 2=QUERY_MARKER; keys/values live in [3, vocab_size)
    if vocab_size < 3 + 2 * kv_pairs:
        raise ValueError("vocab_size too small for distinct keys and values.")
    pool = rng.sample(range(3, vocab_size), 2 * kv_pairs)
    keys = pool[:kv_pairs]
    vals = pool[kv_pairs:]
    kv_map = dict(zip(keys, vals))

    tokens: List[int] = []
    for k, v in zip(keys, vals):
        tokens.extend([k, v])
    tokens.append(1)  # SEP

    chosen_keys = rng.sample(keys, min(num_queries, kv_pairs))
    query_positions: List[int] = []
    targets: List[int] = []
    for qk in chosen_keys:
        tokens.append(2)  # QUERY_MARKER
        tokens.append(qk)
        query_positions.append(len(tokens) - 1)
        targets.append(kv_map[qk])
        tokens.append(kv_map[qk])

    if len(tokens) > seq_len:
        raise ValueError(f"Sequence length {len(tokens)} exceeds --seq-len {seq_len}.")
    pad_len = seq_len - len(tokens)
    tokens.extend([0] * pad_len)

    return {
        "tokens": tokens,
        "query_positions": query_positions,
        "targets": targets,
        "kv_pairs": kv_pairs,
    }


def write_split(path: Path, rows: List[Dict]) -> str:
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            line = json.dumps(row, separators=(",", ":")) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic MQAR dataset.")
    parser.add_argument("--out", type=Path, default=Path("data/mqar"))
    parser.add_argument("--train", type=int, default=4000)
    parser.add_argument("--val", type=int, default=500)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--kv-pairs", type=int, default=16)
    parser.add_argument("--num-queries", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    train_rows = [
        make_example(rng, args.vocab_size, args.kv_pairs, args.num_queries, args.seq_len)
        for _ in range(args.train)
    ]
    val_rows = [
        make_example(rng, args.vocab_size, args.kv_pairs, args.num_queries, args.seq_len)
        for _ in range(args.val)
    ]

    train_sha = write_split(args.out / "train.jsonl", train_rows)
    val_sha = write_split(args.out / "val.jsonl", val_rows)
    manifest = {
        "seed": args.seed,
        "vocab_size": args.vocab_size,
        "kv_pairs": args.kv_pairs,
        "num_queries": args.num_queries,
        "seq_len": args.seq_len,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_sha256": train_sha,
        "val_sha256": val_sha,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare_mqar] Wrote {len(train_rows)} train + {len(val_rows)} val examples to {args.out}")
    print(f"[prepare_mqar] val_sha256={val_sha[:16]}...")


if __name__ == "__main__":
    main()
