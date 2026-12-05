"""Turn the last solution and critic verdict into the protocol final_message."""

from __future__ import annotations

from ple_harness.models import CriticVerdict, ParsedTask, Solution


def format_final(
    parsed: ParsedTask,
    solution: Solution | None,
    verdicts: list[CriticVerdict],
    retries: int,
    critic_enabled: bool,
) -> str:
    lines: list[str] = []
    if solution is None:
        lines.append("No structured solution was produced.")
    else:
        lines.append(solution.summary.strip())
        lines.append(f"Deliverable: {solution.deliverable_path}")
    if not critic_enabled:
        lines.append("Critic: disabled")
    elif not verdicts:
        lines.append("Critic: not run")
    else:
        last = verdicts[-1]
        lines.append(f"Critic: {'PASS' if last.passed else 'FAIL'} after {retries} revision(s)")
        for check in last.checks:
            state = "pass" if check.passed else "fail"
            lines.append(f"- {check.name}: {state}: {check.detail}")
    if parsed.illustrative:
        lines.append("Sample: illustrative, not an official PLE task.")
    return "\n".join(lines).strip()
