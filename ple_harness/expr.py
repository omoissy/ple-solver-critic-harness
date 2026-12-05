"""Evaluate a small arithmetic expression against pint quantities.

The walker accepts numbers, symbols, addition, multiplication, powers, and
sqrt. Anything else is rejected so a model-written expression cannot call
arbitrary Python.
"""

from __future__ import annotations

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations

from ple_harness.models import Quantity
from ple_harness.units import UnitError, quantity

_ALLOWED_FUNCTIONS = {"sqrt": sp.sqrt}


def parse_math(expression: str) -> sp.Expr:
    if "__" in expression or "\\" in expression:
        raise UnitError("unsupported expression")
    try:
        expr = parse_expr(
            expression,
            local_dict=dict(_ALLOWED_FUNCTIONS),
            transformations=standard_transformations,
            evaluate=True,
        )
    except Exception as exc:
        raise UnitError(f"cannot parse {expression!r}: {exc}") from exc
    for atom in expr.atoms(sp.Function):
        if atom.func.__name__ not in _ALLOWED_FUNCTIONS:
            raise UnitError(f"function {atom.func.__name__} is not allowed")
    return expr


def evaluate_expression(expression: str, inputs: dict[str, Quantity]):
    values = {name: quantity(item.value, item.unit) for name, item in inputs.items()}
    return _walk(parse_math(expression), values)


def _walk(expr: sp.Expr, values: dict):
    if expr.is_Symbol:
        name = str(expr)
        if name not in values:
            raise UnitError(f"missing input {name}")
        return values[name]
    if expr.is_Number:
        return float(expr)
    if expr.func is sp.Add:
        acc = _walk(expr.args[0], values)
        for arg in expr.args[1:]:
            acc = acc + _walk(arg, values)
        return acc
    if expr.func is sp.Mul:
        acc = _walk(expr.args[0], values)
        for arg in expr.args[1:]:
            acc = acc * _walk(arg, values)
        return acc
    if expr.func is sp.Pow:
        base = _walk(expr.args[0], values)
        exponent = expr.args[1]
        if not exponent.is_Number:
            raise UnitError("only numeric exponents are allowed")
        return base ** float(exponent)
    if isinstance(expr, sp.Function) and expr.func.__name__ == "sqrt":
        return _walk(expr.args[0], values) ** 0.5
    raise UnitError(f"unsupported expression node {getattr(expr.func, '__name__', expr.func)}")
