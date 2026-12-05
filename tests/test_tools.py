import asyncio
import json

import pytest

from ple_harness.session import LocalSession
from ple_harness.tools import execute_tool, numpy_calc, pint_convert, sympy_eval


def test_sympy_eval_numeric():
    assert float(sympy_eval({"expression": "w * L**2 / 8", "substitutions": {"w": 12, "L": 8}})) == 96


def test_sympy_rejects_attribute_access():
    with pytest.raises(Exception):
        sympy_eval({"expression": "__import__('os')"})


def test_numpy_dot_and_mean():
    assert json.loads(numpy_calc({"op": "dot", "a": [1, 2], "b": [3, 4]})) == 11
    assert json.loads(numpy_calc({"op": "mean", "values": [2, 4, 6]})) == 4


def test_pint_convert_kilonewton_meter():
    converted = json.loads(pint_convert({"value": 96, "from_unit": "kN*m", "to_unit": "N*m"}))
    assert converted["value"] == pytest.approx(96000)


def test_file_tool_roundtrip(tmp_path):
    async def check():
        session = LocalSession("instruction", str(tmp_path))
        wrote = await execute_tool(session, "write_file", {"path": "note.txt", "content": "hello"})
        assert "wrote" in wrote
        assert await execute_tool(session, "read_file", {"path": "note.txt"}) == "hello"
        listing = await execute_tool(session, "list_files", {"path": "."})
        assert "note.txt" in listing

    asyncio.run(check())
