"""Load the illustrative sample set, and the gated official dev set when HF_TOKEN can read it."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field

from ple_harness.models import ReferenceCheck, Solution

OFFICIAL_REPO = "google/physical-engineerings-last-exam"
PROBE_PATH = "tasks/data-hall-mep-routing/instruction.md"
_API = "https://huggingface.co"


class SampleTask(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    title: str
    illustrative: bool = True
    instruction: str
    reference: list[ReferenceCheck]
    scripted_first: Solution
    scripted_revised: Solution


class DatasetAccessError(RuntimeError):
    """The official dataset did not return the requested file."""

    def __init__(self, status: int, detail: str):
        self.status = status
        self.detail = detail
        super().__init__(f"HTTP {status}: {detail}")


def samples_dir() -> Path:
    override = os.environ.get("PLE_SAMPLES")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent / "samples"


def load_sample_tasks(root: Path | None = None) -> list[SampleTask]:
    directory = root or samples_dir()
    paths = sorted(directory.glob("*/task.json"))
    if not paths:
        raise FileNotFoundError(f"no illustrative tasks in {directory}")
    return [SampleTask.model_validate_json(path.read_text(encoding="utf-8")) for path in paths]


def huggingface_headers() -> tuple[dict[str, str], bool]:
    """Attach HF_TOKEN or HUGGING_FACE_HUB_TOKEN when one is set. Never log the token."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {"Accept": "application/json"}
    if not token:
        return headers, False
    headers["Authorization"] = f"Bearer {token}"
    return headers, True


async def probe_official(client: httpx.AsyncClient | None = None) -> dict:
    """Check metadata and one instruction file. File bytes are the reachability test."""
    headers, present = huggingface_headers()
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=30.0)
    try:
        meta = await client.get(f"{_API}/api/datasets/{OFFICIAL_REPO}", headers=headers)
        blob = await client.get(f"{_API}/datasets/{OFFICIAL_REPO}/resolve/main/{PROBE_PATH}", headers=headers)
    finally:
        if owns_client:
            await client.aclose()
    gated = None
    if meta.status_code == 200:
        try:
            gated = meta.json().get("gated")
        except json.JSONDecodeError:
            gated = None
    detail = "" if blob.status_code == 200 else blob.text[:300].replace("\n", " ")
    return {
        "repo": OFFICIAL_REPO,
        "token_present": present,
        "metadata_status": meta.status_code,
        "gated": gated,
        "file_probe": PROBE_PATH,
        "file_status": blob.status_code,
        "reachable": blob.status_code == 200,
        "detail": detail,
    }


async def fetch_official_instruction(task_id: str, client: httpx.AsyncClient | None = None) -> str:
    """Download one official instruction. Raises DatasetAccessError when the file is gated."""
    if not task_id or "/" in task_id or ".." in task_id:
        raise ValueError(f"invalid task id {task_id!r}")
    headers, _present = huggingface_headers()
    url = f"{_API}/datasets/{OFFICIAL_REPO}/resolve/main/tasks/{task_id}/instruction.md"
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=60.0)
    try:
        response = await client.get(url, headers=headers)
    finally:
        if owns_client:
            await client.aclose()
    if response.status_code != 200:
        raise DatasetAccessError(response.status_code, response.text[:300].replace("\n", " "))
    return response.text
