"""Shared unit registry and comparison helpers."""

from __future__ import annotations

from pint import DimensionalityError, UnitRegistry

ureg = UnitRegistry()


class UnitError(ValueError):
    """A unit string or expression could not be evaluated."""


def quantity(value: float, unit: str):
    try:
        return ureg.Quantity(float(value), unit or "dimensionless")
    except Exception as exc:  # pint raises a family of Definition errors
        raise UnitError(f"cannot parse {value} {unit!r}: {exc}") from exc


def same_dimensionality(unit_a: str, unit_b: str) -> bool:
    return quantity(1.0, unit_a).dimensionality == quantity(1.0, unit_b).dimensionality


def same_scale(unit_a: str, unit_b: str) -> bool:
    """True when the units match, including scale (kN*m is not N*m)."""
    left = quantity(1.0, unit_a)
    right = quantity(1.0, unit_b)
    if left.dimensionality != right.dimensionality:
        return False
    return abs(float(left.to(right.units).magnitude) - 1.0) <= 1e-9


def close(value_a: float, unit_a: str, value_b: float, unit_b: str, tolerance: float) -> bool:
    """Relative comparison after converting both quantities to base units."""
    try:
        left = quantity(value_a, unit_a).to_base_units()
        right = quantity(value_b, unit_b).to_base_units()
    except DimensionalityError:
        return False
    if left.dimensionality != right.dimensionality:
        return False
    left_m = float(left.magnitude)
    right_m = float(right.magnitude)
    scale = max(abs(left_m), abs(right_m), 1e-12)
    return abs(left_m - right_m) / scale <= tolerance
