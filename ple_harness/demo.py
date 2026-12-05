"""Run one illustrative task through the WebSocket server and a local evaluator."""

from __future__ import annotations

import asyncio
import base64
import json
import tempfile
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from ple_harness.backend import build_backend
from ple_harness.dataset import load_sample_tasks
from ple_harness.scoring import score_deliverable
from ple_harness.server import handle_connection
from ple_harness.session import MAX_FRAME_BYTES, LocalSession


async def run_demo(task_id: str = "beam-moment") -> dict:
    tasks = load_sample_tasks()
    by_id = {task.id: task for task in tasks}
    task = by_id[task_id]
    backend = build_backend("scripted", by_id)
    logs: list[str] = []
    with tempfile.TemporaryDirectory(prefix="ple-demo-") as tmp:
        workdir = Path(tmp)
        frame = {
            "type": "task",
            "protocol": 1,
            "session": "demo",
            "instruction": task.instruction,
            "workdir": str(workdir),
            "limits": {
                "agent_timeout_sec": 600,
                "exec_timeout_sec": 60,
                "max_output_bytes": 100000,
                "max_write_bytes": 10000000,
            },
            "mcp_servers": [],
        }
        server = await serve(
            lambda ws: handle_connection(ws, backend),
            "127.0.0.1",
            0,
            max_size=MAX_FRAME_BYTES,
            ping_interval=None,
        )
        socket = next(iter(server.sockets))
        port = socket.getsockname()[1]
        try:
            done = await asyncio.wait_for(_client(port, frame, workdir, logs), timeout=30)
        finally:
            server.close()
            await server.wait_closed()
        deliverable_path = workdir / task.scripted_revised.deliverable_path
        text = deliverable_path.read_text(encoding="utf-8") if deliverable_path.is_file() else ""
        score, notes = score_deliverable(text, task.reference)
    return {
        "task_id": task_id,
        "score": score,
        "notes": notes,
        "deliverable": text,
        "final_message": done.get("final_message", ""),
        "logs": logs,
        "done_type": done.get("type"),
    }


async def _client(port: int, frame: dict, workdir: Path, logs: list[str]) -> dict:
    local = LocalSession(frame["instruction"], str(workdir), frame["limits"])
    async with connect(
        f"ws://127.0.0.1:{port}",
        max_size=MAX_FRAME_BYTES,
        ping_interval=None,
    ) as ws:
        await ws.send(json.dumps(frame))
        while True:
            raw = await ws.recv()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            message = json.loads(raw)
            kind = message.get("type")
            if kind in {"done", "error"}:
                return message
            if kind == "log":
                logs.append(str(message.get("text") or ""))
                continue
            if kind == "usage":
                continue
            await ws.send(json.dumps(await _reply(local, message)))


async def _reply(local: LocalSession, message: dict) -> dict:
    kind = message.get("type")
    request_id = message.get("id")
    try:
        if kind == "exec":
            result = await local.exec(str(message["command"]), int(message.get("timeout_sec") or 120))
            return {"type": "result", "id": request_id, **result}
        if kind == "read_file":
            text = await local.read_text(str(message["path"]))
            data = text.encode("utf-8")
            return {
                "type": "result",
                "id": request_id,
                "ok": True,
                "content_b64": base64.b64encode(data).decode("ascii"),
                "size": len(data),
                "truncated": False,
            }
        if kind == "write_file":
            data = base64.b64decode(message.get("content_b64") or "")
            size = await local.write_text(
                str(message["path"]),
                data.decode("utf-8"),
                append=bool(message.get("append")),
            )
            return {"type": "result", "id": request_id, "ok": True, "size": size}
        if kind == "http":
            return {"type": "result", "id": request_id, "ok": False, "error": "demo evaluator has no MCP server"}
        return {"type": "result", "id": request_id, "ok": False, "error": f"unknown request {kind}"}
    except Exception as exc:
        return {"type": "result", "id": request_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    outcome = asyncio.run(run_demo())
    print(f"demo task {outcome['task_id']} via websocket, backend=scripted")
    for line in outcome["logs"]:
        print(f"log: {line}")
    print("--- final_message ---")
    print(outcome["final_message"])
    print("--- deliverable ---")
    print(outcome["deliverable"])
    print(f"illustrative score {outcome['score']} notes={outcome['notes']}")
    raise SystemExit(0 if outcome["score"] == 1 and outcome["done_type"] == "done" else 1)


if __name__ == "__main__":
    main()
