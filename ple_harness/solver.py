"""Tool-calling solver. The scripted backend answers in one turn; live models may call tools."""

from __future__ import annotations

import json

from pydantic import ValidationError

from ple_harness.backend import ModelBackend
from ple_harness.models import ChatMessage, ParsedTask, Solution
from ple_harness.reflection import CriticMemory
from ple_harness.session import Workspace
from ple_harness.tools import TOOL_SPECS, execute_tool

_SYSTEM = """You are the solver in an engineering harness. The workspace has no internet access.
Use sympy_eval, numpy_calc, pint_convert, read_file, write_file, list_files, and exec to compute.
When you finish, reply with one JSON object and no other text. The object must include:
summary, deliverable_path, deliverable_text, quantities, derivations, balances, bounds, format_spec.
Every derivation expression must use the input names and, when evaluated with those units, equal the result.
deliverable_text is the exact file body. Put the unit the task requires in that body.
A deterministic critic will re-derive the expressions, check dimensions, bounds, conservation, and the file format.
"""


def parse_solution(text: str) -> Solution | None:
    decoder = json.JSONDecoder()
    start = 0
    while True:
        index = text.find("{", start)
        if index < 0:
            return None
        try:
            obj, _end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            start = index + 1
            continue
        if isinstance(obj, dict):
            try:
                return Solution.model_validate(obj)
            except ValidationError:
                pass
        start = index + 1


def initial_messages(parsed: ParsedTask) -> list[ChatMessage]:
    lines = [parsed.instruction, "", "Parsed givens:"]
    if parsed.givens:
        lines.extend(f"- {item.name} = {item.value} {item.unit}" for item in parsed.givens)
    else:
        lines.append("- (none parsed)")
    if parsed.deliverable_path:
        lines.append(f"Deliverable path: {parsed.deliverable_path}")
    lines.append("Reply with one JSON solution when the deliverable is ready.")
    return [
        ChatMessage(role="system", content=_SYSTEM),
        ChatMessage(role="user", content="\n".join(lines)),
    ]


def revision_message(
    verdict_issues: list[str],
    previous: Solution | None,
    memory: CriticMemory | None = None,
) -> ChatMessage:
    lines = ["Critic rejected the solution.", "Issues:"]
    lines.extend(f"- {issue}" for issue in verdict_issues)
    if memory is not None:
        lines.extend(memory.render())
    if previous is not None:
        lines.append("Previous solution JSON:")
        lines.append(previous.model_dump_json())
    lines.append("Reply with a corrected JSON solution only.")
    return ChatMessage(role="user", content="\n".join(lines))


async def solve(
    workspace: Workspace,
    backend: ModelBackend,
    messages: list[ChatMessage],
    max_steps: int = 8,
) -> tuple[Solution | None, int, int, int]:
    """Run tool calls until the model returns a solution JSON. The first call always runs."""
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    for step in range(max_steps):
        left = workspace.time_left()
        if step > 0 and left is not None and left < 1:
            break
        response = await backend.complete(messages, TOOL_SPECS)
        input_tokens += response.input_tokens
        output_tokens += response.output_tokens
        cache_read_tokens += response.cache_read_tokens
        if response.input_tokens or response.output_tokens:
            await workspace.usage(
                response.model or backend.name,
                response.input_tokens,
                response.output_tokens,
                response.cache_read_tokens,
            )
        if response.tool_calls:
            messages.append(ChatMessage(role="assistant", content=response.content, tool_calls=response.tool_calls))
            for call in response.tool_calls:
                await workspace.log(f"tool {call.name}")
                output = await execute_tool(workspace, call.name, call.arguments)
                messages.append(ChatMessage(role="tool", content=output, tool_call_id=call.id))
            continue
        solution = parse_solution(response.content)
        if solution is not None:
            return solution, input_tokens, output_tokens, cache_read_tokens
        messages.append(ChatMessage(role="assistant", content=response.content))
        messages.append(ChatMessage(role="user", content="Reply with one JSON solution object only."))
    return None, input_tokens, output_tokens, cache_read_tokens
