"""Score saved LLM responses and generate summary metrics (JSON, CSV, Markdown)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from petrocalc.scoring import grade_response


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    p_hat = successes / total
    denom = 1.0 + (z**2) / total
    center = (p_hat + (z**2) / (2.0 * total)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def score_run_dir(dataset_path: Path, raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Grade all JSONL files in raw_dir and write metrics.json, graded.csv, and report.md."""
    problems = {row["id"]: row for row in _load_jsonl(dataset_path)}
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(raw_dir.glob("*.jsonl"))
    if not raw_files:
        raise FileNotFoundError(f"No raw run JSONL files found in {raw_dir}")

    summary: dict[str, Any] = {"models": {}}
    graded_rows: list[dict[str, Any]] = []

    for raw_file in raw_files:
        entries = _load_jsonl(raw_file)
        if not entries:
            continue
        model_name = entries[0].get("model", raw_file.stem)
        correct_cnt = 0
        numeric_ok_cnt = 0
        by_domain: dict[str, list[bool]] = defaultdict(list)
        by_diff: dict[str, list[bool]] = defaultdict(list)
        errors: Counter[str] = Counter()
        traps: Counter[str] = Counter()

        for entry in entries:
            prob = problems.get(entry["id"])
            if prob is None:
                continue
            res = grade_response(prob, str(entry.get("response", "")))
            correct_cnt += int(res.correct)
            numeric_ok_cnt += int(res.numeric_ok)
            by_domain[prob["domain"]].append(res.correct)
            by_diff[prob["difficulty"]].append(res.correct)
            if not res.correct:
                errors[res.error_label] += 1
                if res.trap_label:
                    traps[res.trap_label] += 1

            graded_rows.append(
                {
                    "model": model_name,
                    "id": prob["id"],
                    "domain": prob["domain"],
                    "difficulty": prob["difficulty"],
                    "truth": prob["answer"],
                    "unit": prob["unit"],
                    "predicted": res.predicted,
                    "predicted_unit": res.predicted_unit,
                    "correct": res.correct,
                    "numeric_ok": res.numeric_ok,
                    "error_label": res.error_label,
                    "trap_label": res.trap_label or "",
                }
            )

        total = sum(len(v) for v in by_domain.values())
        ci_lo, ci_hi = wilson_interval(correct_cnt, total)
        summary["models"][model_name] = {
            "total": total,
            "correct": correct_cnt,
            "accuracy": round(correct_cnt / total, 4) if total else 0.0,
            "numeric_only_accuracy": round(numeric_ok_cnt / total, 4) if total else 0.0,
            "ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "by_domain": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_domain.items())},
            "by_difficulty": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_diff.items())},
            "errors": dict(errors.most_common()),
            "traps": dict(traps.most_common()),
        }

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (out_dir / "graded.csv").open("w", encoding="utf-8", newline="") as fh:
        fieldnames = [
            "model", "id", "domain", "difficulty", "truth", "unit",
            "predicted", "predicted_unit", "correct", "numeric_ok", "error_label", "trap_label",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(graded_rows)

    md_lines = [
        "# PetroCalc Evaluation Report",
        "",
        "| Model | Correct | Accuracy | 95% Wilson CI | Numeric-only |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for model_name, stats in summary["models"].items():
        lo, hi = stats["ci_95"]
        md_lines.append(
            f"| `{model_name}` | {stats['correct']}/{stats['total']} | "
            f"{stats['accuracy'] * 100:.1f}% | {lo * 100:.1f}–{hi * 100:.1f}% | "
            f"{stats['numeric_only_accuracy'] * 100:.1f}% |"
        )
    (out_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade saved LLM responses and generate reports.")
    parser.add_argument("--dataset", type=Path, default=Path("data/benchmark_v1.jsonl"))
    parser.add_argument("--raw-dir", type=Path, default=Path("runs/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/report"))
    args = parser.parse_args()

    summary = score_run_dir(args.dataset, args.raw_dir, args.out_dir)
    print(f"Graded {len(summary['models'])} model(s). Reports written to {args.out_dir}.")


if __name__ == "__main__":
    main()
