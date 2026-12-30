# Methodology

## Dataset design

`petrocalc.generator` produces **120 deterministic problems** (`data/benchmark_v1.jsonl`) from 36 parameterized engineering functions across 6 domains:

- **20 problems per domain** (`reservoir`, `petrophysics`, `drilling`, `production`, `well_testing`, `pvt`)
- **Difficulty tiers**: `easy`, `medium`, `hard` (multi-step conversions, extra/irrelevant data, chained equations)
- Fixed PRNG seed (`20261230`) so regeneration reproduces identical prompts and answer keys.

Each JSONL record contains:

```json
{
  "id": "DRL-001",
  "domain": "drilling",
  "family": "hydrostatic_pressure",
  "difficulty": "easy",
  "prompt": "...",
  "answer": 5197.92,
  "unit": "psi",
  "rel_tol": 0.02,
  "abs_tol": 0.5,
  "traps": [
    {"label": "used_md_instead_of_tvd", "value": 6166.16}
  ],
  "inputs": { ... }
}
```

## Prompting protocol

Models are queried at `temperature = 0` with a single-shot prompt asking for a clear final line:

```
Final answer: <number> <unit>
```

The scorer prefers an explicit `Final answer:` line, and falls back to the last numeric value with an optional unit if the tag is omitted.

## Grading

An answer is marked **correct** if both conditions hold:

1. Numeric error satisfies `|pred - truth| <= max(abs_tol, rel_tol * |truth|)`.
2. If a unit is parsed from the model output, it matches or is dimensionally equivalent to the requested unit.

## Error labels

Wrong responses are classified in priority order:

| Label | Meaning |
|---|---|
| `no_answer` | No numeric final answer could be extracted. |
| `unit_mismatch` | Value is numerically close after unit conversion, or contradicts the requested unit. |
| `known_trap` | Value matches a precomputed engineering mistake (e.g., MD instead of TVD, °F instead of °R, `ln` instead of `log10`). |
| `scale_error` | Off by a power of 10 (`10x`, `100x`, `0.1x`, `0.01x`, `1000x`, `0.001x`). |
| `sign_error` | Matches the negated reference value. |
| `arithmetic_near_miss` | Within 10% of the answer (typically rounding or minor arithmetic slip). |
| `formula_or_calc_error` | Any other incorrect numeric answer. |
