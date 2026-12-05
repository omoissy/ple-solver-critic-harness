"""Dimensional analysis of each declared derivation."""

from __future__ import annotations

from ple_harness.expr import evaluate_expression
from ple_harness.models import CriticCheck, Solution
from ple_harness.units import UnitError, quantity


def check_dimensions(solution: Solution, _deliverable: str) -> list[CriticCheck]:
    if not solution.derivations:
        return [CriticCheck(name="dimensions", passed=True, detail="no derivations to check")]
    checks: list[CriticCheck] = []
    for deriv in solution.derivations:
        try:
            got = evaluate_expression(deriv.expression, deriv.inputs)
            claimed = quantity(deriv.result.value, deriv.result.unit)
        except UnitError as exc:
            checks.append(CriticCheck(name="dimensions", passed=False, detail=f"{deriv.name}: {exc}"))
            continue
        if got.dimensionality != claimed.dimensionality:
            checks.append(
                CriticCheck(
                    name="dimensions",
                    passed=False,
                    detail=(
                        f"{deriv.name}: expression has dimensionality {got.dimensionality}, "
                        f"result unit {deriv.result.unit!r} is {claimed.dimensionality}"
                    ),
                )
            )
            continue
        checks.append(
            CriticCheck(
                name="dimensions",
                passed=True,
                detail=f"{deriv.name}: {got.dimensionality} matches {deriv.result.unit}",
            )
        )
    return checks
