"""Plain state machine: route, solve, criticize, revise, format.

A state machine keeps the serve process inside the kit's 2 CPU / 4 GB limit.
The critic is deterministic and replaces an LLM verifier.
"""

from __future__ import annotations

import time
from enum import Enum

from ple_harness.backend import ModelBackend, estimate_cost
from ple_harness.critic.engine import Checker, review
from ple_harness.formatter import format_final
from ple_harness.models import CriticCheck, CriticVerdict, RunResult, Solution
from ple_harness.reflection import CriticMemory
from ple_harness.router import route
from ple_harness.session import Workspace
from ple_harness.solver import initial_messages, revision_message, solve


class Phase(str, Enum):
    ROUTE = "route"
    SOLVE = "solve"
    CRITICIZE = "criticize"
    REVISE = "revise"
    FORMAT = "format"
    FINISH = "finish"


def revision_allowed(retries: int, max_revisions: int, workspace: Workspace, wrap_up_sec: float) -> bool:
    if retries >= max_revisions:
        return False
    left = workspace.time_left()
    if left is None:
        return True
    return left > wrap_up_sec


async def run_loop(
    workspace: Workspace,
    backend: ModelBackend,
    *,
    critic_enabled: bool = True,
    max_revisions: int = 2,
    wrap_up_sec: float = 60.0,
    checkers: list[Checker] | None = None,
) -> RunResult:
    started = time.perf_counter()
    phase = Phase.ROUTE
    parsed = route(workspace.instruction)
    messages = initial_messages(parsed)
    solution: Solution | None = None
    verdicts: list[CriticVerdict] = []
    retries = 0
    memory = CriticMemory()
    stalled = False
    phases: list[str] = []
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0

    while phase is not Phase.FINISH:
        if workspace.cancelled.is_set() and phase is not Phase.FORMAT:
            phase = Phase.FORMAT
        phases.append(phase.value)
        await workspace.log(f"phase {phase.value}")

        if phase is Phase.ROUTE:
            phase = Phase.SOLVE
            continue

        if phase is Phase.SOLVE:
            solution, in_tok, out_tok, cache_tok = await solve(workspace, backend, messages)
            input_tokens += in_tok
            output_tokens += out_tok
            cache_read_tokens += cache_tok
            if solution is not None:
                await _publish(workspace, solution)
            phase = Phase.CRITICIZE if critic_enabled else Phase.FORMAT
            continue

        if phase is Phase.CRITICIZE:
            verdict = _verdict(solution, checkers)
            verdicts.append(verdict)
            if verdict.passed:
                await workspace.log("critic pass")
                phase = Phase.FORMAT
            else:
                memory.record(verdict.issues)
                await workspace.log("critic fail: " + " | ".join(verdict.issues))
                if stalled:
                    phase = Phase.FORMAT
                elif revision_allowed(retries, max_revisions, workspace, wrap_up_sec):
                    phase = Phase.REVISE
                else:
                    phase = Phase.FORMAT
            continue

        if phase is Phase.REVISE:
            retries += 1
            issues = verdicts[-1].issues if verdicts else ["solution missing"]
            messages.append(revision_message(issues, solution, memory))
            previous = solution
            solution, in_tok, out_tok, cache_tok = await solve(workspace, backend, messages)
            if solution is not None and previous is not None and solution == previous:
                # The same answer will get the same verdict; stop spending the retry budget.
                stalled = True
                await workspace.log("revision made no change; no further revisions")
            input_tokens += in_tok
            output_tokens += out_tok
            cache_read_tokens += cache_tok
            if solution is not None:
                await _publish(workspace, solution)
            phase = Phase.CRITICIZE
            continue

        if phase is Phase.FORMAT:
            final = format_final(parsed, solution, verdicts, retries, critic_enabled)
            workspace.final_message = final
            phase = Phase.FINISH

    wrote = False
    if solution is not None and solution.deliverable_path:
        try:
            await workspace.read_text(solution.deliverable_path)
            wrote = True
        except (FileNotFoundError, OSError):
            wrote = False
    elapsed = time.perf_counter() - started
    return RunResult(
        task_id=parsed.task_id,
        phases=phases,
        final_message=workspace.final_message,
        deliverable_path=solution.deliverable_path if solution else "",
        deliverable_text=solution.deliverable_text if solution else "",
        wrote_file=wrote,
        solution=solution,
        verdicts=verdicts,
        retries=retries,
        critic_enabled=critic_enabled,
        elapsed_sec=elapsed,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cost_usd=estimate_cost(input_tokens, output_tokens),
        logs=list(workspace.logs),
    )


def _verdict(solution: Solution | None, checkers: list[Checker] | None) -> CriticVerdict:
    if solution is None:
        check = CriticCheck(name="format", passed=False, detail="solver did not return a solution")
        return CriticVerdict(passed=False, checks=[check], issues=["format: solver did not return a solution"])
    return review(solution, solution.deliverable_text, checkers)


async def _publish(workspace: Workspace, solution: Solution) -> None:
    if solution.deliverable_path and solution.deliverable_text:
        await workspace.write_text(solution.deliverable_path, solution.deliverable_text)
