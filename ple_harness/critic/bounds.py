"""Physical bounds: universal constraints and bounds the solution declares."""

from __future__ import annotations

from ple_harness.models import BoundSpec, CriticCheck, Quantity, Solution
from ple_harness.units import UnitError, quantity, ureg

_LENGTH = ureg.Quantity(1, "m").dimensionality
_AREA = ureg.Quantity(1, "m**2").dimensionality
_VOLUME = ureg.Quantity(1, "m**3").dimensionality
_TEMPERATURE = ureg.Quantity(1, "kelvin").dimensionality


def check_bounds(solution: Solution, _deliverable: str) -> list[CriticCheck]:
    checks: list[CriticCheck] = []
    seen_names: set[str] = set()
    for item in solution.quantities:
        seen_names.add(item.name)
        checks.append(_universal(item))
    for bound in solution.bounds:
        if bound.name not in seen_names:
            checks.append(_universal(Quantity(name=bound.name, value=bound.value, unit=bound.unit)))
        checks.append(_explicit(bound))
    seen = bool(checks)
    if not seen:
        return [CriticCheck(name="bounds", passed=True, detail="no quantities to bound")]
    return checks


def _universal(item: Quantity) -> CriticCheck:
    try:
        qty = quantity(item.value, item.unit)
    except UnitError as exc:
        return CriticCheck(name="bounds", passed=False, detail=f"{item.name}: {exc}")
    name = item.name.lower()
    detail = None
    if qty.dimensionality == _LENGTH and item.value <= 0:
        detail = f"{item.name}: length must be positive"
    elif qty.dimensionality == _AREA and item.value <= 0:
        detail = f"{item.name}: area must be positive"
    elif qty.dimensionality == _VOLUME and item.value <= 0:
        detail = f"{item.name}: volume must be positive"
    elif qty.dimensionality == _TEMPERATURE and float(qty.to("kelvin").magnitude) < 0:
        detail = f"{item.name}: absolute temperature is below 0 K"
    elif name in {"efficiency", "eta", "eff"} or "efficiency" in name:
        if not 0.0 <= item.value <= 1.0:
            detail = f"{item.name}: efficiency {item.value} is outside [0, 1]"
    elif "probability" in name and not 0.0 <= item.value <= 1.0:
        detail = f"{item.name}: probability {item.value} is outside [0, 1]"
    elif name in {"factor_of_safety", "safety_factor", "fos"} and item.value <= 0:
        detail = f"{item.name}: factor of safety must be positive"
    if detail:
        return CriticCheck(name="bounds", passed=False, detail=detail)
    return CriticCheck(name="bounds", passed=True, detail=f"{item.name}: within universal bounds")


def _explicit(bound: BoundSpec) -> CriticCheck:
    if bound.minimum is not None and bound.value < bound.minimum:
        return CriticCheck(
            name="bounds",
            passed=False,
            detail=f"{bound.name}: {bound.value} is below minimum {bound.minimum} {bound.unit}",
        )
    if bound.maximum is not None and bound.value > bound.maximum:
        return CriticCheck(
            name="bounds",
            passed=False,
            detail=f"{bound.name}: {bound.value} is above maximum {bound.maximum} {bound.unit}",
        )
    return CriticCheck(name="bounds", passed=True, detail=f"{bound.name}: inside declared limits")
