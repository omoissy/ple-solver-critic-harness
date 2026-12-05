import json

from ple_harness.critic.format_check import check_format
from ple_harness.models import FormatSpec
from tests.helpers import json_spec, solution


def test_json_with_required_unit_passes():
    body = json.dumps({"moment": 96, "unit": "kilonewton * meter"})
    item = solution(
        deliverable_text=body,
        format_spec=json_spec(["moment", "unit"], {"moment": "kN*m"}),
    )
    checks = check_format(item, body)
    assert checks[0].passed


def test_wrong_unit_scale_fails():
    body = json.dumps({"moment": 96, "unit": "N*m"})
    item = solution(
        deliverable_text=body,
        format_spec=json_spec(["moment", "unit"], {"moment": "kN*m"}),
    )
    checks = check_format(item, body)
    assert not checks[0].passed
    assert "unit" in checks[0].detail


def test_missing_key_fails():
    body = json.dumps({"unit": "kN*m"})
    item = solution(deliverable_text=body, format_spec=json_spec(["moment", "unit"], {"moment": "kN*m"}))
    checks = check_format(item, body)
    assert not checks[0].passed
    assert "missing keys" in checks[0].detail


def test_invalid_json_fails():
    item = solution(deliverable_text="{nope", format_spec=json_spec(["moment"]))
    checks = check_format(item, "{nope")
    assert not checks[0].passed


def test_empty_deliverable_fails():
    checks = check_format(solution(deliverable_text="  "), "  ")
    assert not checks[0].passed


def test_csv_header_passes():
    body = "name,stress\ncolumn,25\n"
    item = solution(
        deliverable_path="out.csv",
        deliverable_text=body,
        format_spec=FormatSpec(kind="csv", required_keys=["name", "stress"]),
    )
    checks = check_format(item, body)
    assert checks[0].passed


def test_csv_missing_column_fails():
    body = "name\ncolumn\n"
    item = solution(
        deliverable_text=body,
        format_spec=FormatSpec(kind="csv", required_keys=["name", "stress"]),
    )
    checks = check_format(item, body)
    assert not checks[0].passed
