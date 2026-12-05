"""WebSocket harness server. One connection is one task, matching the PLE kit."""

from __future__ import annotations

import asyncio
import json
import os

from pydantic import ValidationError
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from ple_harness.backend import build_backend
from ple_harness.loop import run_loop
from ple_harness.models import TaskFrame
from ple_harness.session import MAX_FRAME_BYTES, Cancelled, WsSession

LISTEN_HOST = "0.0.0.0"


async def handle_connection(ws, backend, **loop_kwargs):
    raw = await ws.recv()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        task = TaskFrame.model_validate_json(raw)
    except ValidationError as exc:
        await ws.send(json.dumps({"type": "error", "message": f"expected a task frame: {exc.errors()[0]['type']}"}))
        return None
    session = WsSession(ws, task)
    reader = asyncio.create_task(session.read_loop())
    await asyncio.sleep(0)
    try:
        result = await run_loop(session, backend, **loop_kwargs)
        await session.send_done(result.final_message)
        return result
    except Cancelled:
        text = session.final_message or "Cancelled before the deliverable was ready."
        try:
            await session.send_done(text)
        except (Cancelled, ConnectionClosed):
            pass
        return None
    except Exception as exc:
        try:
            await session.send_error(f"{type(exc).__name__}: {exc}")
        except (Cancelled, ConnectionClosed):
            pass
        return None
    finally:
        reader.cancel()


async def serve_forever(backend=None) -> None:
    port = int(os.environ["PORT"])
    selected = backend or build_backend()

    async def handler(ws):
        await handle_connection(ws, selected)

    async with serve(
        handler,
        LISTEN_HOST,
        port,
        max_size=MAX_FRAME_BYTES,
        ping_interval=None,
    ):
        await asyncio.Future()


def main() -> None:
    asyncio.run(serve_forever())


if __name__ == "__main__":
    main()
