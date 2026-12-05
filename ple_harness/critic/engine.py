"""Run the pluggable deterministic checkers and collect one verdict."""

from __future__ import annotations

from collections.abc import Callable

from ple_harness.critic.bounds import check_bounds
from ple_harness.critic.conservation import check_conservation
from ple_harness.critic.dimensions import check_dimensions
from ple_harness.critic.format_check import check_format
from ple_harness.critic.rederive import check_rederive
from ple_harness.models import CriticCheck, CriticVerdict, Solution

Checker = Callable[[Solution, str], list[CriticCheck]]

DEFAULT_CHECKERS: list[Checker] = [
    check_dimensions,
    check_bounds,
    check_conservation,
    check_rederive,
    check_format,
]


def review(
    solution: Solution,
    deliverable: str,
    checkers: list[Checker] | None = None,
) -> CriticVerdict:
    checks: list[CriticCheck] = []
    for checker in checkers or DEFAULT_CHECKERS:
        name = getattr(checker, "__name__", "checker")
        try:
            checks.extend(checker(solution, deliverable))
        except Exception as exc:  # a checker bug should become a failed check, not a crash
            checks.append(CriticCheck(name=name, passed=False, detail=f"{type(exc).__name__}: {exc}"))
    issues = [f"{check.name}: {check.detail}" for check in checks if not check.passed]
    return CriticVerdict(passed=not issues, checks=checks, issues=issues)
