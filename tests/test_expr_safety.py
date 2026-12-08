import pytest
import sympy as sp

from ple_harness.expr import evaluate_expression, parse_math
from ple_harness.models import Quantity
from ple_harness.tools import sympy_eval
from ple_harness.units import UnitError

INJECTIONS = [
    "__import__('os').system('id')",
    "__import__(\"os\").system(\"id\")",
    "().__class__.__bases__[0].__subclasses__()",
    "x.__class__",
    "x.real",
    "lambda: 1",
    "(lambda x: x)(1)",
    "exec('import os')",
    "eval('1')",
    "open('/etc/passwd')",
    "os.system('id')",
    "getattr(x, 'y')",
    "Symbol('x')",
    "Integer(5)",
    "sympify('x')",
    "x; import os",
    "x\nimport os",
    "x if y else z",
    "[x for x in y]",
    "{'a': 1}",
    "x[0]",
    "x__class__",
    "_x",
    "x @ y",
    "x ^ 2",
    "f(x)",
    "sin(x)",
    "sqrt(x, y)",
    "2x",
    "10**1000",
    "9**9**9",
    "(" * 200 + "x" + ")" * 200,
    "x" * 2000,
    "",
]


@pytest.mark.parametrize("expression", INJECTIONS)
def test_parse_math_rejects_injection_and_unsupported_syntax(expression):
    with pytest.raises(UnitError):
        parse_math(expression)


@pytest.mark.parametrize("expression", INJECTIONS[:12])
def test_sympy_tool_reports_injection_as_an_error(expression):
    with pytest.raises(UnitError):
        sympy_eval({"expression": expression})


def test_parse_math_never_calls_parse_expr(monkeypatch):
    import sympy.parsing.sympy_parser as parser

    def boom(*args, **kwargs):
        raise AssertionError("parse_expr must not be used")

    monkeypatch.setattr(parser, "parse_expr", boom)
    assert parse_math("w * L**2 / 8") == sp.Symbol("w") * sp.Symbol("L") ** 2 / 8


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("w * L**2 / 8", sp.Symbol("w") * sp.Symbol("L") ** 2 / 8),
        ("P_hydraulic / P_electric", sp.Symbol("P_hydraulic") / sp.Symbol("P_electric")),
        ("-x**2", -(sp.Symbol("x") ** 2)),
        ("2**-1", sp.Rational(1, 2)),
        ("a**b**c", sp.Symbol("a") ** (sp.Symbol("b") ** sp.Symbol("c"))),
        ("(a + b) * c - d / e", (sp.Symbol("a") + sp.Symbol("b")) * sp.Symbol("c") - sp.Symbol("d") / sp.Symbol("e")),
        ("sqrt(a * b)", sp.sqrt(sp.Symbol("a") * sp.Symbol("b"))),
        ("pi * d**2 / 4", sp.pi * sp.Symbol("d") ** 2 / 4),
        ("E * I", sp.Symbol("E") * sp.Symbol("I")),
    ],
)
def test_parse_math_keeps_arithmetic(expression, expected):
    assert sp.simplify(parse_math(expression) - expected) == 0


def test_float_literals():
    assert float(parse_math("1.5e3")) == 1500.0
    assert float(parse_math(".5")) == 0.5


def test_evaluate_expression_with_units_and_pi():
    area = evaluate_expression("pi * d**2 / 4", {"d": Quantity(name="d", value=2.0, unit="m")})
    assert area.to("m**2").magnitude == pytest.approx(3.14159265, rel=1e-6)
