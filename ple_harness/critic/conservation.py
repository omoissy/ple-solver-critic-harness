"""Conservation checks for declared mass, volume, energy, and charge balances."""

from __future__ import annotations

from ple_harness.models import Balance, CriticCheck, Quantity, Solution
from ple_harness.units import UnitError, quantity

# Reference units fix the expected dimensionality for each balance kind.
_KIND_UNITS = {
    "mass": "kg",
    "volume": "m**3",
    "volumetric_flow": "m**3/s",
    "mass_flow": "kg/s",
    "energy": "J",
    "power": "W",
    "charge": "C",
    "current": "A",
    "momentum": "kg*m/s",
}


def check_conservation(solution: Solution, _deliverable: str) -> list[CriticCheck]:
    if not solution.balances:
        return [CriticCheck(name="conservation", passed=True, detail="no balances to check")]
    return [_one(balance) for balance in solution.balances]


def _one(balance: Balance) -> CriticCheck:
    expected = _KIND_UNITS[balance.kind]
    try:
        expected_dim = quantity(1.0, expected).dimensionality
        inflow = _total(balance.inflows, expected_dim, "inflow")
        outflow = _total(balance.outflows, expected_dim, "outflow")
        if balance.accumulation is None:
            accumulation = quantity(0.0, expected)
        else:
            accumulation = _as_kind(balance.accumulation, expected_dim, "accumulation")
        residual = inflow - outflow - accumulation
    except UnitError as exc:
        return CriticCheck(name="conservation", passed=False, detail=f"{balance.kind}: {exc}")
    residual_m = abs(float(residual.to_base_units().magnitude))
    scale = max(
        abs(float(inflow.to_base_units().magnitude)),
        abs(float(outflow.to_base_units().magnitude)),
        1e-12,
    )
    relative = residual_m / scale
    if relative > balance.tolerance:
        return CriticCheck(
            name="conservation",
            passed=False,
            detail=(
                f"{balance.kind}: inflow {inflow} minus outflow {outflow} "
                f"leaves residual {residual} (relative {relative:.4g})"
            ),
        )
    return CriticCheck(
        name="conservation",
        passed=True,
        detail=f"{balance.kind}: balanced within relative tolerance {balance.tolerance}",
    )


def _total(items: list[Quantity], expected_dim, role: str):
    if not items:
        raise UnitError(f"{role} list is empty")
    total = _as_kind(items[0], expected_dim, role)
    for item in items[1:]:
        total = total + _as_kind(item, expected_dim, role)
    return total


def _as_kind(item: Quantity, expected_dim, role: str):
    qty = quantity(item.value, item.unit)
    if qty.dimensionality != expected_dim:
        raise UnitError(
            f"{role} {item.name} has dimensionality {qty.dimensionality}, expected {expected_dim}"
        )
    return qty
