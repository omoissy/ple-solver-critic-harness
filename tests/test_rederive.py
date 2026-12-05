import json

from ple_harness.critic.rederive import check_rederive
from ple_harness.models import Derivation, FormatSpec
from tests.helpers import json_spec, qty, solution


def _moment(result_value: float, result_unit: str) -> Derivation:
    return Derivation(
        name="moment",
        expression="w * L**2 / 8",
        inputs={"w": qty("w", 12, "kN/m"), "L": qty("L", 8, "m")},
        result=qty("moment", result_value, result_unit),
    )


def test_expression_matches_result():
    body = json.dumps({"moment": 96, "unit": "kN*m"})
    item = solution(
        deliverable_text=body,
        derivations=[_moment(96, "kN*m")],
        format_spec=json_spec(["moment", "unit"], {"moment": "kN*m"}),
    )
    checks = check_rederive(item, body)
    assert all(check.passed for check in checks)


def test_kilonewton_reported_as_newton_fails():
    body = json.dumps({"moment": 96, "unit": "N*m"})
    item = solution(deliverable_text=body, derivations=[_moment(96, "N*m")])
    checks = check_rederive(item, body)
    assert any(not check.passed for check in checks)
    assert any("evaluates to" in check.detail for check in checks)


def test_deliverable_number_disagrees_with_result():
    body = json.dumps({"moment": 10, "unit": "kN*m"})
    item = solution(
        deliverable_text=body,
        derivations=[_moment(96, "kN*m")],
        format_spec=FormatSpec(kind="json", required_keys=["moment", "unit"], unit_key="unit"),
    )
    checks = check_rederive(item, body)
    assert any(not check.passed and "deliverable" in check.detail for check in checks)
