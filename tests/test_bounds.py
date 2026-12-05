from ple_harness.critic.bounds import check_bounds
from ple_harness.models import BoundSpec
from tests.helpers import qty, solution


def test_positive_length_passes():
    checks = check_bounds(solution(quantities=[qty("span", 8, "m")]), "")
    assert checks[0].passed


def test_negative_length_fails():
    checks = check_bounds(solution(quantities=[qty("span", -1, "m")]), "")
    assert not checks[0].passed
    assert "length" in checks[0].detail


def test_non_positive_area_fails():
    checks = check_bounds(solution(quantities=[qty("area", 0, "m**2")]), "")
    assert not checks[0].passed


def test_efficiency_above_one_fails():
    checks = check_bounds(solution(quantities=[qty("efficiency", 1.35, "dimensionless")]), "")
    assert not checks[0].passed
    assert "efficiency" in checks[0].detail


def test_efficiency_fraction_passes():
    checks = check_bounds(solution(quantities=[qty("pump_efficiency", 0.75, "dimensionless")]), "")
    assert checks[0].passed


def test_absolute_temperature_below_zero_fails():
    checks = check_bounds(solution(quantities=[qty("T", -5, "kelvin")]), "")
    assert not checks[0].passed
    assert "0 K" in checks[0].detail


def test_explicit_maximum_fails():
    bound = BoundSpec(name="stress", value=40, unit="MPa", maximum=25)
    checks = check_bounds(solution(bounds=[bound]), "")
    assert any(not check.passed and "maximum" in check.detail for check in checks)


def test_probability_out_of_range_fails():
    checks = check_bounds(solution(quantities=[qty("probability_fail", 1.2, "dimensionless")]), "")
    assert not checks[0].passed
