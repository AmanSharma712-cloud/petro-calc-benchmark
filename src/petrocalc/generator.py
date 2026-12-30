"""Deterministic generator for the 120-problem PetroCalc benchmark dataset."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from petrocalc.bank import DOMAIN_BUILDERS

DEFAULT_SEED = 20261230
PROBLEMS_PER_DOMAIN = 20


def build_benchmark(seed: int = DEFAULT_SEED, per_domain: int = PROBLEMS_PER_DOMAIN) -> list[dict[str, Any]]:
    """Build a balanced, deterministic list of petroleum engineering problems."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    for domain, (prefix, builders) in DOMAIN_BUILDERS.items():
        idx = 1
        while idx <= per_domain:
            builder = builders[(idx - 1) % len(builders)]
            problem = builder(rng)
            problem["id"] = f"{prefix}-{idx:03d}"
            # Put id first for tidy JSONL inspection.
            ordered = {
                "id": problem["id"],
                "domain": problem["domain"],
                "family": problem["family"],
                "difficulty": problem["difficulty"],
                "prompt": problem["prompt"],
                "answer": problem["answer"],
                "unit": problem["unit"],
                "rel_tol": problem["rel_tol"],
                "abs_tol": problem["abs_tol"],
                "traps": problem["traps"],
                "inputs": problem["inputs"],
            }
            records.append(ordered)
            idx += 1

    return records


def write_dataset(records: list[dict[str, Any]], output_path: Path, summary_csv: Path | None = None) -> None:
    """Write benchmark JSONL and an optional CSV overview sheet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    if summary_csv is not None:
        summary_csv.parent.mkdir(parents=True, exist_ok=True)
        with summary_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["id", "domain", "family", "difficulty", "answer", "unit", "prompt"],
            )
            writer.writeheader()
            for row in records:
                writer.writerow({key: row[key] for key in writer.fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the PetroCalc benchmark dataset.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="PRNG seed for reproducibility.")
    parser.add_argument("--per-domain", type=int, default=PROBLEMS_PER_DOMAIN, help="Problems per domain.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/benchmark_v1.jsonl"),
        help="Destination JSONL file.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/benchmark_overview.csv"),
        help="Optional CSV summary table.",
    )
    args = parser.parse_args()

    records = build_benchmark(seed=args.seed, per_domain=args.per_domain)
    write_dataset(records, args.output, args.csv)
    print(f"Wrote {len(records)} problems to {args.output} and overview to {args.csv}.")


if __name__ == "__main__":
    main()
