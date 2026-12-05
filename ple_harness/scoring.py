"""Score illustrative deliverables against the authored reference. Not the official PLE grader."""

from __future__ import annotations

import json

from ple_harness.models import ReferenceCheck
from ple_harness.units import UnitError, close


def score_deliverable(text: str, checks: list[ReferenceCheck]) -> tuple[float, list[str]]:
    if not checks:
        return 0.0, ["no reference checks"]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return 0.0, ["deliverable is not JSON"]
    if not isinstance(data, dict):
        return 0.0, ["deliverable JSON must be an object"]
    unit = data.get("unit")
    if not isinstance(unit, str) or not unit.strip():
        return 0.0, ["deliverable has no unit string"]
    passed = 0
    notes: list[str] = []
    for check in checks:
        raw = data.get(check.key)
        if not isinstance(raw, (int, float)):
            notes.append(f"missing numeric {check.key}")
            continue
        try:
            ok = close(float(raw), unit, check.value, check.unit, check.tolerance)
        except UnitError as exc:
            notes.append(f"{check.key}: {exc}")
            continue
        if ok:
            passed += 1
        else:
            notes.append(f"{check.key} disagrees with the illustrative reference")
    return passed / len(checks), notes
