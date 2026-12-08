"""Task workspace access: a local directory, or the PLE WebSocket protocol."""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import os
import shlex
import signal
import time
from pathlib import Path
from typing import Any, Protocol

from websockets.exceptions import ConnectionClosed

from ple_harness.models import TaskFrame

MAX_FRAME_BYTES = 16 * 1024 * 1024
_MAX_LOG_CHARS = 20_000


class Cancelled(Exception):
    """The evaluator cancelled the task or closed the socket."""


class TaskError(Exception):
    """The evaluator rejected a request."""


class Workspace(Protocol):
    instruction: str
    workdir: str
    logs: list[str]

    def time_left(self) -> float | None: ...

    async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]: ...

    async def read_text(self, path: str) -> str: ...

    async def write_text(self, path: str, content: str, append: bool = False) -> int: ...

    async def list_files(self, path: str = ".") -> list[str]: ...

    async def log(self, text: str) -> None: ...

    async def usage(self, model: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0) -> None: ...


def resolve_under(workdir: Path, path: str) -> Path:
    raw = Path(path)
    target = raw if raw.is_absolute() else workdir / raw
    resolved = target.resolve()
    root = workdir.resolve()
    if resolved != root and root not in resolved.parents:
        raise PermissionError(f"path escapes the workspace: {path}")
    return resolved


def clip_output(text: str, max_bytes: int) -> tuple[str, bool]:
    raw = text.encode("utf-8", "replace")
    if len(raw) <= max_bytes:
        return text, False
    half = max(1, max_bytes // 2)
    head = raw[:half].decode("utf-8", "ignore")
    tail = raw[-half:].decode("utf-8", "ignore")
    return f"{head}\n...[truncated]...\n{tail}", True


def _minimal_env(workdir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(Path(workdir).resolve()),
        "LANG": "C.UTF-8",
    }


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def _exec_result(code: int, message: str) -> dict[str, Any]:
    return {"ok": True, "exit_code": code, "output": message, "truncated": False, "timed_out": False}


class LocalSession:
    """In-process workspace used by the local eval runner, the demo and tests. It is not a sandbox."""

    def __init__(self, instruction: str, workdir: str, limits: dict[str, Any] | None = None):
        self.instruction = instruction
        self.workdir = workdir
        self.logs: list[str] = []
        self.usages: list[dict[str, Any]] = []
        self.final_message = ""
        self.cancelled = asyncio.Event()
        limits = limits or {}
        self.max_output_bytes = int(limits.get("max_output_bytes") or 100_000)
        self.exec_timeout_sec = int(limits.get("exec_timeout_sec") or 600)
        budget = limits.get("agent_timeout_sec")
        self.deadline = time.monotonic() + float(budget) if isinstance(budget, (int, float)) and budget > 0 else None
        Path(workdir).mkdir(parents=True, exist_ok=True)

    def time_left(self) -> float | None:
        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()

    async def exec(self, command: str | list[str], timeout_sec: int = 120) -> dict[str, Any]:
        """Run one program in the workspace directory. This is not a sandbox.

        The command is split with shlex and started without a shell, so pipes,
        redirection, globbing and variable expansion are not available. The child
        gets a minimal environment (PATH, HOME set to the workspace, LANG) rather
        than this process's environment, so API keys are not passed on.
        """
        timeout = max(1, min(int(timeout_sec), self.exec_timeout_sec))
        try:
            argv = shlex.split(command) if isinstance(command, str) else [str(part) for part in command]
        except ValueError as exc:
            return _exec_result(2, f"cannot parse command: {exc}")
        if not argv:
            return _exec_result(2, "empty command")
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=self.workdir,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=_minimal_env(self.workdir),
                start_new_session=True,
            )
        except FileNotFoundError:
            return _exec_result(127, f"command not found: {argv[0]}")
        except PermissionError:
            return _exec_result(126, f"permission denied: {argv[0]}")
        timed_out = False
        try:
            output, _ = await asyncio.wait_for(proc.communicate(), timeout)
            code = proc.returncode if proc.returncode is not None else 1
        except asyncio.TimeoutError:
            _kill_group(proc)
            output, _ = await proc.communicate()
            timed_out = True
            code = 124
        text, truncated = clip_output(output.decode("utf-8", "replace"), self.max_output_bytes)
        return {"ok": True, "exit_code": code, "output": text, "truncated": truncated, "timed_out": timed_out}

    async def read_text(self, path: str) -> str:
        target = resolve_under(Path(self.workdir), path)
        if not target.is_file():
            raise FileNotFoundError(path)
        return target.read_text(encoding="utf-8", errors="replace")

    async def write_text(self, path: str, content: str, append: bool = False) -> int:
        target = resolve_under(Path(self.workdir), path)
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8") as handle:
            handle.write(content)
        return len(content.encode("utf-8"))

    async def list_files(self, path: str = ".") -> list[str]:
        target = resolve_under(Path(self.workdir), path)
        if not target.is_dir():
            raise NotADirectoryError(path)
        return sorted(child.name for child in target.iterdir())

    async def log(self, text: str) -> None:
        self.logs.append(text.replace("\n", " ")[:_MAX_LOG_CHARS])

    async def usage(self, model: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0) -> None:
        self.usages.append(
            {
                "model": model,
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
                "cache_read_tokens": int(cache_read_tokens),
            }
        )


class WsSession:
    """One evaluator connection. Requests are the protocol v1 frames."""

    def __init__(self, ws: Any, task: TaskFrame):
        self.ws = ws
        self.task = task
        self.instruction = task.instruction
        self.workdir = task.workdir or "/app"
        self.logs: list[str] = []
        self.usages: list[dict[str, Any]] = []
        self.final_message = ""
        self.cancelled = asyncio.Event()
        budget = task.limits.agent_timeout_sec
        self.deadline = time.monotonic() + float(budget) if isinstance(budget, (int, float)) and budget > 0 else None
        self.exec_timeout_sec = task.limits.exec_timeout_sec
        self._ids = itertools.count(1)
        self._waiting: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._send_lock = asyncio.Lock()

    def time_left(self) -> float | None:
        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()

    async def read_loop(self) -> None:
        try:
            async for frame in self.ws:
                if isinstance(frame, bytes):
                    frame = frame.decode("utf-8")
                try:
                    message = json.loads(frame)
                except json.JSONDecodeError:
                    continue
                if not isinstance(message, dict):
                    continue
                if message.get("type") == "result" and isinstance(message.get("id"), str):
                    future = self._waiting.get(message["id"])
                    if future is not None and not future.done():
                        future.set_result(message)
                elif message.get("type") == "cancel":
                    self.cancelled.set()
                    break
        except ConnectionClosed:
            pass
        finally:
            self.cancelled.set()
            for future in self._waiting.values():
                if not future.done():
                    future.set_exception(Cancelled())
            self._waiting.clear()

    async def send(self, message: dict[str, Any]) -> None:
        frame = json.dumps(message, allow_nan=False)
        if len(frame.encode("utf-8")) > MAX_FRAME_BYTES:
            raise TaskError("protocol frame exceeds 16 MiB")
        try:
            async with self._send_lock:
                await self.ws.send(frame)
        except ConnectionClosed as exc:
            self.cancelled.set()
            raise Cancelled() from exc

    async def request(self, kind: str, **fields: Any) -> dict[str, Any]:
        if self.cancelled.is_set():
            raise Cancelled()
        request_id = str(next(self._ids))
        payload = {"type": kind, "id": request_id, **{key: value for key, value in fields.items() if value is not None}}
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._waiting[request_id] = future
        try:
            await self.send(payload)
            result = await future
        finally:
            self._waiting.pop(request_id, None)
        if not result.get("ok", True):
            raise TaskError(str(result.get("error") or "request failed"))
        return result

    async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
        timeout = max(1, min(int(timeout_sec), self.exec_timeout_sec))
        return await self.request("exec", command=command, timeout_sec=timeout)

    async def read_text(self, path: str) -> str:
        result = await self.request("read_file", path=path)
        raw = base64.b64decode(result.get("content_b64") or b"")
        return raw.decode("utf-8", "replace")

    async def write_text(self, path: str, content: str, append: bool = False) -> int:
        data = content.encode("utf-8")
        if len(data) > 10_000_000:
            raise TaskError("write_file payload exceeds 10 MB")
        result = await self.request(
            "write_file",
            path=path,
            content_b64=base64.b64encode(data).decode("ascii"),
            append=append,
        )
        return int(result.get("size") or len(data))

    async def list_files(self, path: str = ".") -> list[str]:
        result = await self.exec(f"ls -1 {shlex.quote(path)}")
        return [line for line in result["output"].splitlines() if line and line != "...[truncated]..."]

    async def log(self, text: str) -> None:
        clean = text.replace("\n", " ")[:_MAX_LOG_CHARS]
        self.logs.append(clean)
        await self.send({"type": "log", "text": clean})

    async def usage(self, model: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0) -> None:
        record = {
            "model": model,
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "cache_read_tokens": int(cache_read_tokens),
        }
        self.usages.append(record)
        await self.send({"type": "usage", **record})

    async def send_done(self, message: str) -> None:
        text = message[:200_000]
        self.final_message = text
        await self.send({"type": "done", "final_message": text})

    async def send_error(self, message: str) -> None:
        await self.send({"type": "error", "message": message[:20_000]})
