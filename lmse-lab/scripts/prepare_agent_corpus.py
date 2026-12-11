#!/usr/bin/env python3
"""Generate deterministic local Multi-Hop Search + Python Agent Corpus & Task Splits.

Used in Weeks 18–19 (`lmse/agent_rl/env.py` and `multiturn_grpo.py`).
Includes:
- A local structured knowledge corpus (`corpus.jsonl`) searchable offline without internet.
- Multi-hop reasoning + calculation tasks requiring 2–3 tool calls (`search` + `python`).
- 15% strictly unanswerable tasks where the correct policy must ABSTAIN (`INSUFFICIENT_EVIDENCE`)
  instead of hallucinating — directly testing calibration & hallucination suppression.

Usage:
    python scripts/prepare_agent_corpus.py --out data/agent_bench --tasks 400 --seed 7
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple


REGIONS = ["Alpha", "Boreal", "Caspian", "Delta", "Erebus", "Fjord", "Gobi", "Helios"]
METRICS = ["capacity_mw", "efficiency_pct", "annual_output_gwh", "maintenance_cost_kusd"]


def build_corpus(rng: random.Random, n_facilities: int = 80) -> Tuple[List[Dict], List[Dict]]:
    facilities: List[Dict] = []
    docs: List[Dict] = []
    for idx in range(n_facilities):
        fid = f"FAC-{idx + 100:03d}"
        region = rng.choice(REGIONS)
        year = rng.randint(2016, 2025)
        cap = rng.randint(40, 420)
        eff = rng.randint(72, 96)
        out_gwh = round(cap * (eff / 100.0) * 4.5, 1)
        cost = rng.randint(120, 980)
        record = {
            "facility_id": fid,
            "region": region,
            "commissioned_year": year,
            "capacity_mw": cap,
            "efficiency_pct": eff,
            "annual_output_gwh": out_gwh,
            "maintenance_cost_kusd": cost,
        }
        facilities.append(record)
        docs.append(
            {
                "doc_id": f"doc_{fid}_spec",
                "title": f"{fid} Technical Specification ({region} Sector)",
                "text": (
                    f"Facility {fid} operates in the {region} Sector and was commissioned in {year}. "
                    f"Its rated capacity_mw is {cap} MW with an operational efficiency_pct of {eff}%."
                ),
            }
        )
        docs.append(
            {
                "doc_id": f"doc_{fid}_ops",
                "title": f"{fid} Annual Operations Ledger",
                "text": (
                    f"In the latest audit, {fid} recorded an annual_output_gwh of {out_gwh} GWh "
                    f"and a maintenance_cost_kusd of {cost} thousand USD."
                ),
            }
        )
    return facilities, docs


def build_tasks(
    rng: random.Random,
    facilities: List[Dict],
    n_tasks: int,
    unanswerable_frac: float = 0.15,
) -> List[Dict]:
    tasks: List[Dict] = []
    n_unans = int(round(n_tasks * unanswerable_frac))
    n_ans = n_tasks - n_unans

    for i in range(n_ans):
        f1, f2 = rng.sample(facilities, 2)
        kind = i % 3
        if kind == 0:
            # Multi-hop sum across two facilities (requires 2 searches + python)
            ans = round(f1["annual_output_gwh"] + f2["annual_output_gwh"], 1)
            q = (
                f"Compute the combined annual_output_gwh of {f1['facility_id']} and {f2['facility_id']}. "
                f"Return the numeric value rounded to 1 decimal place."
            )
            gold = f"{ans:.1f}"
            required_tools = ["search", "python"]
        elif kind == 1:
            # Cost per GWh ratio (requires 1 ops search + python division)
            ratio = round(f1["maintenance_cost_kusd"] / f1["annual_output_gwh"], 3)
            q = (
                f"What is the maintenance_cost_kusd per GWh of annual_output_gwh for {f1['facility_id']}? "
                f"Round to 3 decimal places."
            )
            gold = f"{ratio:.3f}"
            required_tools = ["search", "python"]
        else:
            # Difference in capacity_mw between two facilities
            diff = abs(f1["capacity_mw"] - f2["capacity_mw"])
            q = (
                f"Find the absolute difference in capacity_mw between {f1['facility_id']} "
                f"and {f2['facility_id']}."
            )
            gold = str(diff)
            required_tools = ["search", "python"]

        tasks.append(
            {
                "task_id": f"agent_{i:04d}",
                "question": q,
                "answerable": True,
                "gold_answer": gold,
                "required_tools": required_tools,
                "fault_injection": {"tool_timeout_prob": 0.1 if i % 5 == 0 else 0.0},
            }
        )

    for j in range(n_unans):
        missing_fid = f"FAC-{900 + j:03d}"
        tasks.append(
            {
                "task_id": f"agent_unans_{j:04d}",
                "question": (
                    f"What is the annual_output_gwh of {missing_fid}? "
                    f"If the corpus lacks verified evidence, output INSUFFICIENT_EVIDENCE."
                ),
                "answerable": False,
                "gold_answer": "INSUFFICIENT_EVIDENCE",
                "required_tools": ["search"],
                "fault_injection": {"tool_timeout_prob": 0.0},
            }
        )

    rng.shuffle(tasks)
    return tasks


def write_jsonl(path: Path, rows: List[Dict]) -> str:
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            line = json.dumps(row, separators=(",", ":")) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate local Agentic RL corpus & tasks.")
    parser.add_argument("--out", type=Path, default=Path("data/agent_bench"))
    parser.add_argument("--facilities", type=int, default=80)
    parser.add_argument("--tasks", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    facilities, docs = build_corpus(rng, n_facilities=args.facilities)
    tasks = build_tasks(rng, facilities, n_tasks=args.tasks, unanswerable_frac=0.15)

    split_train = int(len(tasks) * 0.7)
    split_dev = int(len(tasks) * 0.85)
    train_tasks = tasks[:split_train]
    dev_tasks = tasks[split_train:split_dev]
    test_tasks = tasks[split_dev:]

    manifest = {
        "seed": args.seed,
        "num_docs": len(docs),
        "counts": {"train": len(train_tasks), "dev": len(dev_tasks), "test_locked": len(test_tasks)},
        "unanswerable_fraction_test": round(
            sum(1 for t in test_tasks if not t["answerable"]) / max(1, len(test_tasks)), 3
        ),
        "sha256": {
            "corpus.jsonl": write_jsonl(args.out / "corpus.jsonl", docs),
            "train.jsonl": write_jsonl(args.out / "train.jsonl", train_tasks),
            "dev.jsonl": write_jsonl(args.out / "dev.jsonl", dev_tasks),
            "test_locked.jsonl": write_jsonl(args.out / "test_locked.jsonl", test_tasks),
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[prepare_agent_corpus] Wrote {len(docs)} corpus docs and "
        f"{len(train_tasks)}/{len(dev_tasks)}/{len(test_tasks)} train/dev/test tasks to {args.out}"
    )


if __name__ == "__main__":
    main()
