"""Validate the deliverable body against the solution's format spec."""

from __future__ import annotations

import json
import math

from ple_harness.models import CriticCheck, Solution
from ple_harness.units import UnitError, same_scale


def check_format(solution: Solution, deliverable: str) -> list[CriticCheck]:
    spec = solution.format_spec
    if not solution.deliverable_path.strip():
        return [CriticCheck(name="format", passed=False, detail="deliverable path is empty")]
    if not deliverable.strip():
        return [CriticCheck(name="format", passed=False, detail="deliverable is empty")]
    if spec.kind == "json":
        return _json(solution, deliverable)
    if spec.kind == "csv":
        return _csv(solution, deliverable)
    missing = [key for key in spec.required_keys if key not in deliverable]
    if missing:
        return [CriticCheck(name="format", passed=False, detail=f"missing text: {', '.join(missing)}")]
    return [CriticCheck(name="format", passed=True, detail=f"{spec.kind} deliverable is non-empty")]


def _json(solution: Solution, deliverable: str) -> list[CriticCheck]:
    spec = solution.format_spec
    try:
        data = json.loads(deliverable)
    except json.JSONDecodeError as exc:
        return [CriticCheck(name="format", passed=False, detail=f"invalid JSON: {exc.msg}")]
    if not isinstance(data, dict):
        return [CriticCheck(name="format", passed=False, detail="JSON deliverable must be an object")]
    missing = [key for key in spec.required_keys if key not in data]
    if missing:
        return [CriticCheck(name="format", passed=False, detail=f"missing keys: {', '.join(missing)}")]
    for key, value in data.items():
        if isinstance(value, float) and not math.isfinite(value):
            return [CriticCheck(name="format", passed=False, detail=f"{key} is not a finite number")]
    if spec.unit_key and spec.value_units:
        declared = data.get(spec.unit_key)
        if not isinstance(declared, str) or not declared.strip():
            return [CriticCheck(name="format", passed=False, detail=f"missing unit field {spec.unit_key}")]
        for key, required in spec.value_units.items():
            try:
                matches = same_scale(declared, required)
            except UnitError as exc:
                return [CriticCheck(name="format", passed=False, detail=f"{key}: {exc}")]
            if not matches:
                return [
                    CriticCheck(
                        name="format",
                        passed=False,
                        detail=f"{key}: unit {declared!r} does not match required {required!r}",
                    )
                ]
    return [CriticCheck(name="format", passed=True, detail="JSON deliverable matches the format spec")]


def _csv(solution: Solution, deliverable: str) -> list[CriticCheck]:
    header = deliverable.splitlines()[0]
    columns = [part.strip() for part in header.split(",")]
    missing = [key for key in solution.format_spec.required_keys if key not in columns]
    if missing:
        return [CriticCheck(name="format", passed=False, detail=f"missing columns: {', '.join(missing)}")]
    return [CriticCheck(name="format", passed=True, detail="CSV header contains the required columns")]
