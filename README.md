# PetroCalc Benchmark

A lightweight, zero-dependency Python benchmark with **120 petroleum engineering calculation problems** for evaluating language models. Reference answers are computed from standard textbook field equations, paired with automatic grading and error classification.

## Overview

Language models often produce plausible engineering explanations while slipping on unit conversions, temperature scales, depth references (MD vs. TVD), or empirical constants. PetroCalc tests that directly with parameterized problems generated from a fixed seed so every run is reproducible.

| Domain | Problems | Topics covered |
|---|---:|---|
| Reservoir engineering | 20 | OOIP, OGIP, recovery factor, radial oil & gas Darcy flow, total compressibility |
| Petrophysics | 20 | Density & sonic porosity, neutron-density RMS, Archie `Sw`, Larionov `Vsh`, HCPV |
| Drilling engineering | 20 | Hydrostatic pressure, ECD, kill mud weight, MAASP, annular velocity, bottoms-up time |
| Production engineering | 20 | Productivity index, Vogel IPR, Fetkovich gas flow, Gilbert choke, BHP traverse, API 14E |
| Well testing | 20 | MDH permeability, drawdown skin, radius of investigation, skin `Δp`, flow efficiency, storage |
| Fluid properties (PVT) | 20 | Real gas density, `Bg`, Standing `Pb` and `Bob`, API gradient, real-gas compressibility |

Equations and constants are documented in [docs/EQUATIONS.md](docs/EQUATIONS.md). Prompting, tolerance rules, and error labels are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Quick start

Requires Python 3.11+. The core package uses only the Python standard library.

```powershell
git clone https://github.com/AmanSharma712-cloud/petro-calc-benchmark.git
cd petro-calc-benchmark
$env:PYTHONPATH = "src"
```

Run the test suite:

```powershell
python -m unittest discover -s tests -v
```

Rebuild the dataset (`data/benchmark_v1.jsonl` and `data/benchmark_overview.csv`):

```powershell
python -m petrocalc.generator
```

## Evaluate a model

### Local Ollama

```powershell
ollama pull llama3.2:3b
python -m petrocalc.runner --backend ollama --model llama3.2:3b
python -m petrocalc.report
```

### OpenAI-compatible API

Set your endpoint and key in environment variables (never commit secrets):

```powershell
$env:PETROCALC_BASE_URL = "https://api.openai.com/v1"
$env:PETROCALC_API_KEY = "sk-..."
python -m petrocalc.runner --backend api --model gpt-4o-mini --limit 20
python -m petrocalc.report
```

Runs write incrementally to `runs/raw/<model>.jsonl`, so interrupted evaluations resume automatically. Reports are written to `runs/report/` as `metrics.json`, `graded.csv`, and `report.md`.

## Error categories

Wrong responses are classified automatically into:

- `no_answer` — no numeric final answer found
- `unit_mismatch` — wrong unit or unapplied unit conversion
- `known_trap` — matched a precomputed engineering mistake (e.g., MD instead of TVD, °F instead of °R, SICP instead of SIDPP)
- `scale_error` — off by a power of 10
- `sign_error` — sign flipped
- `arithmetic_near_miss` — within 10% of the answer
- `formula_or_calc_error` — any other numerical error

## Project layout

```
src/petrocalc/
  conversions.py   field/SI constants and unit aliases
  solvers.py       36 reference petroleum engineering equations
  bank.py          parameterized problem builders + trap calculations
  generator.py     deterministic dataset builder (120 problems)
  scoring.py       answer extraction, grading, error taxonomy
  client.py        Ollama and OpenAI-compatible HTTP client
  runner.py        resumable evaluation CLI
  report.py        metrics JSON, graded CSV, Markdown report
data/
  benchmark_v1.jsonl
  benchmark_overview.csv
docs/
  EQUATIONS.md
  METHODOLOGY.md
tests/
  test_petrocalc.py
```

## Status

Dataset generation, reference solvers, scoring pipeline, and tests are complete. No model evaluation results are checked in yet — run `petrocalc.runner` and `petrocalc.report` against your preferred local or API model to generate metrics.

## References

- Abdullahi, S., Umama, Danyaro, K. U., Chiroma, H., Zakari, A., Abdullahi, M., Muhammad, S. H., & Zawawi, N. A. W. A. (2025). *Large Language Models Applications in Oil and Gas: Case Studies and Insights*. IEEE International Conference on Artificial Intelligence for Sustainable Innovation (AI-SI), pp. 1–6. DOI: [10.1109/AISI66213.2025.11341041](https://doi.org/10.1109/AISI66213.2025.11341041)

## License

[MIT](LICENSE) — Copyright (c) 2026 Aman Sharma.
