"""Re-evaluate declared expressions and compare them with the reported numbers."""

from __future__ import annotations

import json

from ple_harness.expr import evaluate_expression
from ple_harness.models import CriticCheck, Solution
from ple_harness.units import UnitError, close


def check_rederive(solution: Solution, deliverable: str) -> list[CriticCheck]:
    if not solution.derivations:
        checks = [CriticCheck(name="rederive", passed=True, detail="no derivations to recompute")]
    else:
        checks = [_expression(solution, deriv_index) for deriv_index in range(len(solution.derivations))]
    agreement = _deliverable_agreement(solution, deliverable)
    if agreement is not None:
        checks.append(agreement)
    return checks


def _expression(solution: Solution, index: int) -> CriticCheck:
    deriv = solution.derivations[index]
    try:
        got = evaluate_expression(deriv.expression, deriv.inputs)
    except UnitError as exc:
        return CriticCheck(name="rederive", passed=False, detail=f"{deriv.name}: {exc}")
    if close(float(got.magnitude), str(got.units), deriv.result.value, deriv.result.unit, deriv.tolerance):
        return CriticCheck(
            name="rederive",
            passed=True,
            detail=f"{deriv.name}: recomputed {got} agrees with {deriv.result.value} {deriv.result.unit}",
        )
    return CriticCheck(
        name="rederive",
        passed=False,
        detail=(
            f"{deriv.name}: expression evaluates to {got}, "
            f"result says {deriv.result.value} {deriv.result.unit}"
        ),
    )


def _deliverable_agreement(solution: Solution, deliverable: str) -> CriticCheck | None:
    if solution.format_spec.kind != "json" or not deliverable.strip():
        return None
    try:
        data = json.loads(deliverable)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    file_unit = data.get(solution.format_spec.unit_key) if solution.format_spec.unit_key else None
    for deriv in solution.derivations:
        raw = data.get(deriv.result.name)
        if not isinstance(raw, (int, float)):
            continue
        unit = str(file_unit) if isinstance(file_unit, str) and file_unit else deriv.result.unit
        if not close(float(raw), unit, deriv.result.value, deriv.result.unit, deriv.tolerance):
            return CriticCheck(
                name="rederive",
                passed=False,
                detail=(
                    f"{deriv.result.name}: deliverable has {raw} {unit}, "
                    f"derivation result is {deriv.result.value} {deriv.result.unit}"
                ),
            )
    return CriticCheck(name="rederive", passed=True, detail="deliverable numbers match the derivation results")
