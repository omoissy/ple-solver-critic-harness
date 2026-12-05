import asyncio

import httpx
import pytest

from ple_harness.dataset import (
    DatasetAccessError,
    fetch_official_instruction,
    huggingface_headers,
    probe_official,
)


def test_headers_include_token(monkeypatch):
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    headers, present = huggingface_headers()
    assert present
    assert headers["Authorization"] == "Bearer hf_test_token"


def test_headers_empty_without_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    headers, present = huggingface_headers()
    assert not present
    assert "Authorization" not in headers


def _transport(status: int):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/datasets/"):
            return httpx.Response(200, json={"gated": "auto", "id": "google/physical-engineerings-last-exam"})
        if request.url.path.endswith("instruction.md"):
            if status != 200:
                return httpx.Response(status, text="Access to dataset is restricted. Please log in.")
            return httpx.Response(200, text="# task")
        return httpx.Response(404, text="missing")

    return httpx.MockTransport(handler)


def test_probe_records_gated_file_without_leaking_token(monkeypatch):
    async def check():
        monkeypatch.setenv("HF_TOKEN", "hf_secret_token")
        client = httpx.AsyncClient(transport=_transport(401))
        result = await probe_official(client)
        await client.aclose()
        assert result["metadata_status"] == 200
        assert result["gated"] == "auto"
        assert result["file_status"] == 401
        assert result["reachable"] is False
        assert result["token_present"] is True
        assert "hf_secret_token" not in str(result)

    asyncio.run(check())


def test_fetch_instruction_raises_when_gated():
    async def check():
        client = httpx.AsyncClient(transport=_transport(401))
        with pytest.raises(DatasetAccessError) as caught:
            await fetch_official_instruction("data-hall-mep-routing", client)
        await client.aclose()
        assert caught.value.status == 401

    asyncio.run(check())
