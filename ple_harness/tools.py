"""Solver tools: sympy, numpy, pint, and workspace file or shell access."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import sympy as sp

from ple_harness.expr import parse_math
from ple_harness.session import Workspace
from ple_harness.units import quantity

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "sympy_eval",
            "description": "Evaluate or simplify a symbolic arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                    "substitutions": {"type": "object", "additionalProperties": {"type": "number"}},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "numpy_calc",
            "description": "Run a small numeric operation: dot, solve, or mean.",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["dot", "solve", "mean"]},
                    "a": {},
                    "b": {},
                    "values": {"type": "array", "items": {"type": "number"}},
                },
                "required": ["op"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pint_convert",
            "description": "Convert a numeric value from one unit to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the task workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a text file in the task workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List names in a workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exec",
            "description": "Run a bash command in the task workspace. State other than files does not persist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
]


def sympy_eval(arguments: dict[str, Any]) -> str:
    expression = str(arguments["expression"])
    expr = parse_math(expression)
    raw_subs = arguments.get("substitutions") or {}
    if isinstance(raw_subs, str):
        raw_subs = json.loads(raw_subs)
    if raw_subs:
        expr = expr.subs({sp.Symbol(str(key)): float(value) for key, value in raw_subs.items()})
    if expr.free_symbols:
        return str(sp.simplify(expr))
    return str(expr.evalf())


def numpy_calc(arguments: dict[str, Any]) -> str:
    op = arguments["op"]
    if op == "dot":
        return json.dumps(np.dot(np.asarray(arguments["a"], dtype=float), np.asarray(arguments["b"], dtype=float)).tolist())
    if op == "solve":
        solved = np.linalg.solve(np.asarray(arguments["a"], dtype=float), np.asarray(arguments["b"], dtype=float))
        return json.dumps(solved.tolist())
    if op == "mean":
        return json.dumps(float(np.mean(np.asarray(arguments["values"], dtype=float))))
    raise ValueError(f"unknown numpy op {op!r}")


def pint_convert(arguments: dict[str, Any]) -> str:
    converted = quantity(float(arguments["value"]), str(arguments["from_unit"])).to(str(arguments["to_unit"]))
    return json.dumps({"value": float(converted.magnitude), "unit": str(arguments["to_unit"])})


async def execute_tool(workspace: Workspace, name: str, arguments: dict[str, Any]) -> str:
    try:
        if name == "sympy_eval":
            return sympy_eval(arguments)
        if name == "numpy_calc":
            return numpy_calc(arguments)
        if name == "pint_convert":
            return pint_convert(arguments)
        if name == "read_file":
            return _clip(await workspace.read_text(str(arguments["path"])))
        if name == "write_file":
            size = await workspace.write_text(str(arguments["path"]), str(arguments["content"]))
            return f"wrote {size} bytes to {arguments['path']}"
        if name == "list_files":
            names = await workspace.list_files(str(arguments.get("path") or "."))
            return "\n".join(names) if names else "(empty)"
        if name == "exec":
            timeout = int(arguments.get("timeout_sec") or 120)
            result = await workspace.exec(str(arguments["command"]), timeout_sec=timeout)
            return _clip(f"exit code {result['exit_code']}\n{result['output']}")
        return f"error: unknown tool {name}"
    except Exception as exc:
        return f"error: {type(exc).__name__}: {exc}"


def _clip(text: str, limit: int = 20_000) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n...[{len(text) - limit} characters omitted]...\n{text[-half:]}"
