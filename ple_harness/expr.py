"""Evaluate a small arithmetic expression against pint quantities.

Expressions are parsed by a small recursive-descent parser in this module,
not by sympy's parse_expr (which calls eval). The grammar is:

    expr   := term (('+' | '-') term)*
    term   := unary (('*' | '/') unary)*
    unary  := ('+' | '-') unary | power
    power  := atom ['**' unary]
    atom   := NUMBER | NAME | FUNC '(' expr ')' | '(' expr ')'

Only digits, ASCII letters, underscores, spaces, '.', '+', '-', '*', '/', and
parentheses are accepted. Every name becomes a plain sympy Symbol, except
'pi', and a function name must be in the allowlist. Anything else is rejected
before sympy sees it, so a model-written expression cannot call Python.
"""

from __future__ import annotations

import math
import re

import sympy as sp

from ple_harness.models import Quantity
from ple_harness.units import UnitError, quantity

_ALLOWED_FUNCTIONS = {"sqrt": sp.sqrt}
_CONSTANTS = {"pi": sp.pi}
_ALLOWED_CHARS = re.compile(r"[0-9A-Za-z_ \t.+\-*/()]*")
_TOKEN = re.compile(
    r"\s*(?:"
    r"(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z][A-Za-z0-9_]*)"
    r"|(?P<op>\*\*|[+\-*/()])"
    r")"
)
MAX_EXPRESSION_CHARS = 1000
MAX_DEPTH = 64
MAX_EXPONENT = 100
MAX_RESULT_DIGITS = 1000


def _tokenize(expression: str) -> list[tuple[str, str]]:
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise UnitError("expression is too long")
    if not _ALLOWED_CHARS.fullmatch(expression):
        raise UnitError("unsupported expression: only numbers, names, + - * / ** and parentheses are allowed")
    tokens: list[tuple[str, str]] = []
    pos = 0
    text = expression.rstrip()
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if match is None or match.end() == pos:
            raise UnitError(f"unsupported expression near {text[pos:pos + 10]!r}")
        kind = match.lastgroup
        assert kind is not None
        value = match.group(kind)
        if kind == "name" and "__" in value:
            raise UnitError(f"name {value!r} is not allowed")
        tokens.append((kind, value))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.index = 0
        self.depth = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self, value: str | None = None) -> tuple[str, str]:
        token = self.peek()
        if token is None:
            raise UnitError("expression ends early")
        if value is not None and token[1] != value:
            raise UnitError(f"expected {value!r}, found {token[1]!r}")
        self.index += 1
        return token

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise UnitError("expression is nested too deeply")

    def expr(self) -> sp.Expr:
        self._enter()
        value = self.term()
        while (token := self.peek()) is not None and token[1] in {"+", "-"}:
            self.take()
            right = self.term()
            value = sp.Add(value, right) if token[1] == "+" else sp.Add(value, sp.Mul(-1, right))
        self.depth -= 1
        return value

    def term(self) -> sp.Expr:
        value = self.unary()
        while (token := self.peek()) is not None and token[1] in {"*", "/"}:
            self.take()
            right = self.unary()
            value = sp.Mul(value, right) if token[1] == "*" else sp.Mul(value, sp.Pow(right, -1))
        return value

    def unary(self) -> sp.Expr:
        token = self.peek()
        if token is not None and token[1] in {"+", "-"}:
            self._enter()
            self.take()
            operand = self.unary()
            self.depth -= 1
            return operand if token[1] == "+" else sp.Mul(-1, operand)
        return self.power()

    def power(self) -> sp.Expr:
        base = self.atom()
        token = self.peek()
        if token is not None and token[1] == "**":
            self._enter()
            self.take()
            exponent = self.unary()
            self.depth -= 1
            if exponent.is_Number and abs(float(exponent)) > MAX_EXPONENT:
                raise UnitError("exponent is too large")
            if base.is_Number and exponent.is_Number and base != 0:
                magnitude = abs(float(exponent)) * abs(math.log10(abs(float(base)) or 1e-300))
                if magnitude > MAX_RESULT_DIGITS:
                    raise UnitError("power result is too large")
            return sp.Pow(base, exponent)
        return base

    def atom(self) -> sp.Expr:
        kind, value = self.take()
        if kind == "number":
            return sp.Integer(value) if value.isdigit() else sp.Float(value)
        if kind == "name":
            nxt = self.peek()
            if nxt is not None and nxt[1] == "(":
                if value not in _ALLOWED_FUNCTIONS:
                    raise UnitError(f"function {value} is not allowed")
                self.take("(")
                argument = self.expr()
                self.take(")")
                return _ALLOWED_FUNCTIONS[value](argument)
            if value in _CONSTANTS:
                return _CONSTANTS[value]
            return sp.Symbol(value)
        if value == "(":
            inner = self.expr()
            self.take(")")
            return inner
        raise UnitError(f"unexpected {value!r}")


def parse_math(expression: str) -> sp.Expr:
    tokens = _tokenize(str(expression))
    if not tokens:
        raise UnitError("expression is empty")
    parser = _Parser(tokens)
    expr = parser.expr()
    if parser.peek() is not None:
        raise UnitError(f"unexpected {parser.peek()[1]!r} after the expression")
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
    if expr.is_Number or isinstance(expr, sp.NumberSymbol):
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
