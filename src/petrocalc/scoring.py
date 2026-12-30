"""Answer extraction, unit checking, grading, and error classification."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from petrocalc.conversions import CONVERSION_PAIRS, normalize_unit

_NUM_UNIT_RE = re.compile(
    r"(?P<num>[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(?P<unit>[A-Za-z%/^°·0-9\-]+(?:/[A-Za-z0-9\-]+)?)?"
)
_FINAL_LINE_RE = re.compile(r"final\s+answer\s*[:=]\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_LATEX_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")


@dataclass(frozen=True)
class ParsedAnswer:
    value: float | None
    unit: str | None
    raw_snippet: str


@dataclass(frozen=True)
class GradeResult:
    correct: bool
    numeric_ok: bool
    unit_ok: bool
    predicted: float | None
    predicted_unit: str | None
    rel_error: float | None
    error_label: str
    trap_label: str | None = None


def _parse_number_and_unit(text: str) -> ParsedAnswer:
    cleaned = text.replace("**", "").replace("`", "").strip()
    cleaned = cleaned.replace("$", "").replace("\\,", "").replace("×10^", "e").replace("× 10^", "e")
    cleaned = re.sub(r"\*\s*10\^\{?(-?\d+)\}?", r"e\1", cleaned)
    matches = list(_NUM_UNIT_RE.finditer(cleaned))
    if not matches:
        return ParsedAnswer(value=None, unit=None, raw_snippet=cleaned[:80])

    # Prefer the first match on a dedicated final-answer line.
    match = matches[0]
    num_str = match.group("num").replace(",", "")
    try:
        value = float(num_str)
    except ValueError:
        return ParsedAnswer(value=None, unit=None, raw_snippet=cleaned[:80])

    raw_unit = match.group("unit")
    unit = normalize_unit(raw_unit) if raw_unit else None
    if unit in {"", "and", "or", "is", "the", "in", "of", "to", "for", "at"}:
        unit = None
    return ParsedAnswer(value=value, unit=unit, raw_snippet=match.group(0).strip())


def extract_final_answer(response_text: str) -> ParsedAnswer:
    """Extract the model's final numeric answer and optional unit from free text."""
    if not response_text or not response_text.strip():
        return ParsedAnswer(value=None, unit=None, raw_snippet="")

    final_matches = list(_FINAL_LINE_RE.finditer(response_text))
    if final_matches:
        return _parse_number_and_unit(final_matches[-1].group(1))

    boxed_matches = list(_LATEX_BOXED_RE.finditer(response_text))
    if boxed_matches:
        return _parse_number_and_unit(boxed_matches[-1].group(1))

    # Fallback: take the last numeric token in the response.
    all_matches = list(_NUM_UNIT_RE.finditer(response_text.replace("**", "")))
    if not all_matches:
        return ParsedAnswer(value=None, unit=None, raw_snippet="")
    last = all_matches[-1]
    return _parse_number_and_unit(last.group(0))


def _within_tol(pred: float, truth: float, rel_tol: float, abs_tol: float) -> bool:
    if math.isnan(pred) or math.isinf(pred):
        return False
    return abs(pred - truth) <= max(abs_tol, rel_tol * abs(truth))


def _units_compatible(pred_unit: str | None, expected_unit: str) -> bool:
    if pred_unit is None:
        return True
    norm_pred = normalize_unit(pred_unit)
    norm_exp = normalize_unit(expected_unit)
    if norm_pred == norm_exp:
        return True
    # Allow omission of explicit "dimensionless" labels.
    if norm_exp == "dimensionless" and norm_pred in {"dim", "dimensionless", "unitless"}:
        return True
    return False


def _matches_converted_value(pred: float, pred_unit: str | None, truth: float, expected_unit: str) -> bool:
    norm_exp = normalize_unit(expected_unit)
    if pred_unit:
        norm_pred = normalize_unit(pred_unit)
        factor = CONVERSION_PAIRS.get((norm_pred, norm_exp))
        if factor is not None and _within_tol(pred * factor, truth, 0.03, 1e-4):
            return True
    for (src_u, dst_u), factor in CONVERSION_PAIRS.items():
        if dst_u == norm_exp and _within_tol(pred * factor, truth, 0.03, 1e-4):
            return True
    return False


def grade_response(problem: dict[str, Any], response_text: str) -> GradeResult:
    """Grade one LLM response against a benchmark problem dictionary."""
    truth = float(problem["answer"])
    expected_unit = str(problem["unit"])
    rel_tol = float(problem.get("rel_tol", 0.02))
    abs_tol = float(problem.get("abs_tol", 1e-3))

    parsed = extract_final_answer(response_text)
    if parsed.value is None:
        return GradeResult(
            correct=False,
            numeric_ok=False,
            unit_ok=False,
            predicted=None,
            predicted_unit=None,
            rel_error=None,
            error_label="no_answer",
        )

    pred = parsed.value
    rel_err = abs(pred - truth) / abs(truth) if truth != 0 else abs(pred)
    numeric_ok = _within_tol(pred, truth, rel_tol, abs_tol)
    unit_ok = _units_compatible(parsed.unit, expected_unit)

    if numeric_ok and unit_ok:
        return GradeResult(
            correct=True,
            numeric_ok=True,
            unit_ok=True,
            predicted=pred,
            predicted_unit=parsed.unit,
            rel_error=rel_err,
            error_label="correct",
        )

    if numeric_ok and not unit_ok:
        return GradeResult(
            correct=False,
            numeric_ok=True,
            unit_ok=False,
            predicted=pred,
            predicted_unit=parsed.unit,
            rel_error=rel_err,
            error_label="unit_mismatch",
        )

    # Check known conversion mismatches (e.g., % vs fraction, ft/s vs ft/min).
    if _matches_converted_value(pred, parsed.unit, truth, expected_unit):
        return GradeResult(
            correct=False,
            numeric_ok=False,
            unit_ok=False,
            predicted=pred,
            predicted_unit=parsed.unit,
            rel_error=rel_err,
            error_label="unit_mismatch",
        )

    # Check precomputed engineering trap values.
    for trap in problem.get("traps", []):
        trap_val = float(trap["value"])
        if _within_tol(pred, trap_val, 0.03, abs_tol):
            return GradeResult(
                correct=False,
                numeric_ok=False,
                unit_ok=unit_ok,
                predicted=pred,
                predicted_unit=parsed.unit,
                rel_error=rel_err,
                error_label="known_trap",
                trap_label=str(trap["label"]),
            )

    # Check power-of-10 scaling slips.
    for scale in (10.0, 100.0, 1000.0, 0.1, 0.01, 0.001):
        if _within_tol(pred * scale, truth, 0.03, abs_tol):
            return GradeResult(
                correct=False,
                numeric_ok=False,
                unit_ok=unit_ok,
                predicted=pred,
                predicted_unit=parsed.unit,
                rel_error=rel_err,
                error_label="scale_error",
            )

    # Sign flip check.
    if truth != 0 and _within_tol(-pred, truth, 0.03, abs_tol):
        return GradeResult(
            correct=False,
            numeric_ok=False,
            unit_ok=unit_ok,
            predicted=pred,
            predicted_unit=parsed.unit,
            rel_error=rel_err,
            error_label="sign_error",
        )

    # Near miss within 10% (typically rounding or minor arithmetic mistake).
    if _within_tol(pred, truth, 0.10, abs_tol):
        return GradeResult(
            correct=False,
            numeric_ok=False,
            unit_ok=unit_ok,
            predicted=pred,
            predicted_unit=parsed.unit,
            rel_error=rel_err,
            error_label="arithmetic_near_miss",
        )

    return GradeResult(
        correct=False,
        numeric_ok=False,
        unit_ok=unit_ok,
        predicted=pred,
        predicted_unit=parsed.unit,
        rel_error=rel_err,
        error_label="formula_or_calc_error",
    )
