from ple_harness.critic.conservation import check_conservation
from ple_harness.models import Balance
from tests.helpers import qty, solution


def _flow(outflow: float, accumulation: float | None = None) -> Balance:
    return Balance(
        kind="volumetric_flow",
        inflows=[qty("Q1", 4, "L/s"), qty("Q2", 5, "L/s")],
        outflows=[qty("Q3", outflow, "L/s")],
        accumulation=None if accumulation is None else qty("acc", accumulation, "L/s"),
        tolerance=0.02,
    )


def test_balanced_junction_passes():
    checks = check_conservation(solution(balances=[_flow(9)]), "")
    assert checks[0].passed


def test_unbalanced_junction_fails():
    checks = check_conservation(solution(balances=[_flow(10)]), "")
    assert not checks[0].passed
    assert "residual" in checks[0].detail


def test_accumulation_is_included():
    checks = check_conservation(solution(balances=[_flow(6, accumulation=3)]), "")
    assert checks[0].passed


def test_wrong_dimension_fails():
    balance = Balance(
        kind="volumetric_flow",
        inflows=[qty("m_dot", 2, "kg/s")],
        outflows=[qty("Q", 2, "L/s")],
        tolerance=0.02,
    )
    checks = check_conservation(solution(balances=[balance]), "")
    assert not checks[0].passed


def test_no_balances_passes():
    checks = check_conservation(solution(), "")
    assert checks[0].passed
