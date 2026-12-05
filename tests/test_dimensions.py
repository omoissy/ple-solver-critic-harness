from ple_harness.critic.dimensions import check_dimensions
from ple_harness.models import Derivation
from tests.helpers import qty, solution


def _moment(result_unit: str) -> Derivation:
    return Derivation(
        name="moment",
        expression="w * L**2 / 8",
        inputs={"w": qty("w", 12, "kN/m"), "L": qty("L", 8, "m")},
        result=qty("moment", 96, result_unit),
    )


def test_matching_force_length_passes():
    checks = check_dimensions(solution(derivations=[_moment("kN*m")]), "")
    assert len(checks) == 1
    assert checks[0].passed
    assert checks[0].name == "dimensions"


def test_same_dimension_different_scale_still_passes():
    # N*m and kN*m are the same dimensionality. Scale is the re-derivation check.
    checks = check_dimensions(solution(derivations=[_moment("N*m")]), "")
    assert checks[0].passed


def test_incompatible_unit_fails():
    checks = check_dimensions(solution(derivations=[_moment("s")]), "")
    assert not checks[0].passed
    assert "dimensionality" in checks[0].detail


def test_no_derivations_passes():
    checks = check_dimensions(solution(), "")
    assert checks[0].passed
