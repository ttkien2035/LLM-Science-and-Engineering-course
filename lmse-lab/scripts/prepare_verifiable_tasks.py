#!/usr/bin/env python3
"""Generate deterministic Verifiable RLVR Countdown + Arithmetic splits with locked test SHA-256.

Used in Weeks 15–17 (GRPO, DAPO, Dr. GRPO, Monte-Carlo PRM, Test-Time Compute)
so experiments start cleanly with zero train/test contamination.

Usage:
    python scripts/prepare_verifiable_tasks.py --out data/rlvr_countdown --train 2000 --dev 300 --test 500
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def sample_solvable_countdown(
    rng: random.Random, n_nums: int = 4
) -> Tuple[List[int], int, str]:
    """Generate a guaranteed-solvable Countdown puzzle by forward construction."""
    nums = [rng.randint(1, 25) for _ in range(n_nums)]
    # Combine sequentially with exact integer operations
    expr_val = nums[0]
    expr_str = str(nums[0])
    for nxt in nums[1:]:
        ops = ["+", "-", "*"]
        if nxt != 0 and expr_val % nxt == 0 and abs(expr_val) <= 500:
            ops.append("//")
        op = rng.choice(ops)
        if op == "+":
            expr_val = expr_val + nxt
            expr_str = f"({expr_str} + {nxt})"
        elif op == "-":
            if expr_val >= nxt:
                expr_val = expr_val - nxt
                expr_str = f"({expr_str} - {nxt})"
            else:
                expr_val = nxt - expr_val
                expr_str = f"({nxt} - {expr_str})"
        elif op == "*":
            if abs(expr_val * nxt) <= 400:
                expr_val = expr_val * nxt
                expr_str = f"({expr_str} * {nxt})"
            else:
                expr_val = expr_val + nxt
                expr_str = f"({expr_str} + {nxt})"
        else:
            expr_val = expr_val // nxt
            expr_str = f"({expr_str} / {nxt})"

    shuffled = list(nums)
    rng.shuffle(shuffled)
    return shuffled, expr_val, expr_str


def build_unique_puzzles(
    rng: random.Random, total: int, n_nums: int = 4
) -> List[Dict]:
    seen = set()
    rows: List[Dict] = []
    while len(rows) < total:
        nums, target, solution = sample_solvable_countdown(rng, n_nums=n_nums)
        sig = (tuple(sorted(nums)), target)
        if sig in seen or target <= 0 or target > 400:
            continue
        seen.add(sig)
        prompt = (
            f"Using each of the numbers {nums} at most once with +, -, *, /, "
            f"construct an expression equal to {target}. "
            f"Put your final expression inside <answer>...</answer>."
        )
        rows.append(
            {
                "id": f"cd_{len(rows):05d}",
                "numbers": nums,
                "target": target,
                "reference_solution": solution,
                "prompt": prompt,
            }
        )
    return rows


def write_jsonl(path: Path, rows: List[Dict]) -> str:
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            line = json.dumps(row, separators=(",", ":")) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verifiable RLVR Countdown splits.")
    parser.add_argument("--out", type=Path, default=Path("data/rlvr_countdown"))
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--dev", type=int, default=300)
    parser.add_argument("--test", type=int, default=500)
    parser.add_argument("--n-nums", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    all_rows = build_unique_puzzles(rng, args.train + args.dev + args.test, n_nums=args.n_nums)

    train_rows = all_rows[: args.train]
    dev_rows = all_rows[args.train : args.train + args.dev]
    test_rows = all_rows[args.train + args.dev :]

    # Strict disjointness invariant
    train_sigs = {(tuple(sorted(r["numbers"])), r["target"]) for r in train_rows}
    test_sigs = {(tuple(sorted(r["numbers"])), r["target"]) for r in test_rows}
    assert train_sigs.isdisjoint(test_sigs), "Train/test leakage detected!"

    manifest = {
        "seed": args.seed,
        "n_nums": args.n_nums,
        "counts": {"train": len(train_rows), "dev": len(dev_rows), "test_locked": len(test_rows)},
        "sha256": {
            "train.jsonl": write_jsonl(args.out / "train.jsonl", train_rows),
            "dev.jsonl": write_jsonl(args.out / "dev.jsonl", dev_rows),
            "test_locked.jsonl": write_jsonl(args.out / "test_locked.jsonl", test_rows),
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[prepare_verifiable_tasks] Wrote {len(train_rows)} train, {len(dev_rows)} dev, "
        f"{len(test_rows)} locked test puzzles to {args.out}"
    )
    print(f"[prepare_verifiable_tasks] test_locked_sha256={manifest['sha256']['test_locked.jsonl'][:16]}...")


if __name__ == "__main__":
    main()
