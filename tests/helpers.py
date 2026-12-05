"""Builders for critic unit tests."""

from __future__ import annotations

from ple_harness.models import BoundSpec, FormatSpec, Quantity, Solution


def qty(name: str, value: float, unit: str) -> Quantity:
    return Quantity(name=name, value=value, unit=unit)


def solution(**overrides) -> Solution:
    payload = {
        "summary": "test solution",
        "deliverable_path": "out.json",
        "deliverable_text": "{}",
        "quantities": [],
        "derivations": [],
        "balances": [],
        "bounds": [],
        "format_spec": FormatSpec().model_dump(),
    }
    payload.update(overrides)
    return Solution.model_validate(payload)


def json_spec(required: list[str], unit_for: dict[str, str] | None = None) -> FormatSpec:
    return FormatSpec(
        kind="json",
        required_keys=required,
        unit_key="unit" if unit_for else None,
        value_units=unit_for or {},
    )
