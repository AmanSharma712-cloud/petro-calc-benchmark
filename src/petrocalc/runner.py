"""Resumable CLI runner for evaluating LLMs on PetroCalc."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from petrocalc.client import query_ollama, query_openai_compatible

PROMPT_TEMPLATE = (
    "Solve the following petroleum engineering problem step by step.\n"
    "Be careful with field units and conversion constants.\n"
    "End your response with exactly one line in the format:\n"
    "Final answer: <number> {unit}\n\n"
    "Problem:\n{prompt}\n"
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _safe_filename(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


def format_prompt(problem: dict[str, Any]) -> str:
    return PROMPT_TEMPLATE.format(prompt=problem["prompt"], unit=problem["unit"])


def run_evaluation(
    dataset_path: Path,
    model: str,
    backend: str,
    output_dir: Path,
    base_url: str,
    api_key: str,
    limit: int | None = None,
    temperature: float = 0.0,
) -> Path:
    """Evaluate a model sequentially with incremental checkpointing to JSONL."""
    problems = _load_jsonl(dataset_path)
    if limit is not None:
        problems = problems[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{_safe_filename(model)}.jsonl"
    done_ids = {row["id"] for row in _load_jsonl(out_file)}

    remaining = [p for p in problems if p["id"] not in done_ids]
    print(f"Model={model} | backend={backend} | total={len(problems)} | cached={len(done_ids)} | to_run={len(remaining)}")

    with out_file.open("a", encoding="utf-8") as fh:
        for idx, problem in enumerate(remaining, start=1):
            full_prompt = format_prompt(problem)
            t0 = time.perf_counter()
            if backend == "ollama":
                reply = query_ollama(model=model, prompt=full_prompt, base_url=base_url, temperature=temperature)
            else:
                reply = query_openai_compatible(
                    model=model,
                    prompt=full_prompt,
                    base_url=base_url,
                    api_key=api_key,
                    temperature=temperature,
                )
            elapsed = round(time.perf_counter() - t0, 2)
            record = {
                "id": problem["id"],
                "model": model,
                "backend": backend,
                "latency_s": elapsed,
                "response": reply,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"  [{idx}/{len(remaining)}] {problem['id']} ({elapsed}s)")

    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an LLM evaluation against PetroCalc.")
    parser.add_argument("--dataset", type=Path, default=Path("data/benchmark_v1.jsonl"))
    parser.add_argument("--backend", choices=["ollama", "api"], default="ollama")
    parser.add_argument("--model", required=True, help="Model name (e.g. llama3.2:3b or gpt-4o-mini).")
    parser.add_argument("--base-url", default="", help="Override endpoint base URL.")
    parser.add_argument("--api-key", default="", help="API key for --backend api (or set PETROCALC_API_KEY).")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/raw"))
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N problems.")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    base_url = args.base_url or (
        "http://localhost:11434" if args.backend == "ollama" else os.environ.get("PETROCALC_BASE_URL", "https://api.openai.com/v1")
    )
    api_key = args.api_key or os.environ.get("PETROCALC_API_KEY", "")

    run_evaluation(
        dataset_path=args.dataset,
        model=args.model,
        backend=args.backend,
        output_dir=args.out_dir,
        base_url=base_url,
        api_key=api_key,
        limit=args.limit,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
