"""Parse a task instruction into an id, a deliverable path, and numeric givens."""

from __future__ import annotations

import re

from ple_harness.models import ParsedTask, Quantity

_TASK_ID = re.compile(r"^Task-Id:\s*([A-Za-z0-9_-]+)\s*$", re.MULTILINE)
_PATH = re.compile(r"^Deliverable-Path:\s*(\S+)\s*$", re.MULTILINE)
_GIVEN = re.compile(
    r"^Given:\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+(\S+)\s*$",
    re.MULTILINE,
)
_LOOSE_PATH = re.compile(r"\b([\w./-]+\.(?:json|csv|md|txt|yaml|yml))\b")
_ILLUSTRATIVE = re.compile(r"^Illustrative:\s*true\s*$", re.MULTILINE | re.IGNORECASE)


def route(instruction: str) -> ParsedTask:
    task_id = "unknown"
    match = _TASK_ID.search(instruction)
    if match:
        task_id = match.group(1)
    path_match = _PATH.search(instruction) or _LOOSE_PATH.search(instruction)
    givens = [
        Quantity(name=name, value=float(value), unit=unit)
        for name, value, unit in _GIVEN.findall(instruction)
    ]
    return ParsedTask(
        task_id=task_id,
        instruction=instruction,
        deliverable_path=path_match.group(1) if path_match else None,
        givens=givens,
        illustrative=_ILLUSTRATIVE.search(instruction) is not None,
    )
