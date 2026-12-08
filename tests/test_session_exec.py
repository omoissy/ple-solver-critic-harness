import asyncio
import sys

from ple_harness.session import LocalSession


def _run(coro):
    return asyncio.run(coro)


def test_exec_runs_without_a_shell(tmp_path):
    session = LocalSession("instruction", str(tmp_path))
    marker = tmp_path / "pwned"
    result = _run(session.exec(f"echo hello; touch {marker}"))
    assert result["exit_code"] == 0
    assert "hello; touch" in result["output"]
    assert not marker.exists()
    result = _run(session.exec(f"echo $(touch {marker})"))
    assert not marker.exists()
    assert "$(touch" in result["output"]


def test_exec_accepts_quoted_arguments_and_argv(tmp_path):
    session = LocalSession("instruction", str(tmp_path))
    quoted = _run(session.exec("printf '%s|' 'a b' c"))
    assert quoted["output"] == "a b|c|"
    argv = _run(session.exec([sys.executable, "-c", "print(6 * 7)"]))
    assert argv["output"].strip() == "42"


def test_exec_uses_the_workspace_and_a_minimal_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY", "unused")
    session = LocalSession("instruction", str(tmp_path))
    code = "import os; print(os.getcwd()); print(sorted(os.environ))"
    result = _run(session.exec([sys.executable, "-c", code]))
    cwd, env = result["output"].splitlines()[:2]
    assert cwd == str(tmp_path.resolve())
    assert "MODEL_API_KEY" not in env
    assert "HOME" in env and "PATH" in env


def test_exec_missing_program_and_bad_quoting(tmp_path):
    session = LocalSession("instruction", str(tmp_path))
    missing = _run(session.exec("definitely-not-a-real-program-xyz"))
    assert missing["exit_code"] == 127
    bad = _run(session.exec("echo 'unterminated"))
    assert bad["exit_code"] == 2
    empty = _run(session.exec("   "))
    assert empty["exit_code"] == 2


def test_exec_timeout(tmp_path):
    session = LocalSession("instruction", str(tmp_path), {"exec_timeout_sec": 1})
    result = _run(session.exec([sys.executable, "-c", "import time; time.sleep(30)"], timeout_sec=30))
    assert result["timed_out"] is True
    assert result["exit_code"] == 124
