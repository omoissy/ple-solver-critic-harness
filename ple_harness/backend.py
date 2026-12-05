"""Model backends: scripted offline stand-in, Ollama, and the kit's OpenAI-compatible API."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Protocol

import httpx

from ple_harness.models import ChatMessage, ModelResponse, ToolCall

_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class ModelBackend(Protocol):
    name: str

    async def complete(self, messages: list[ChatMessage], tools: list[dict[str, Any]]) -> ModelResponse: ...


class ScriptedBackend:
    """Returns the sample's first solution, then the revised one after a critic rejection.

    This is a development stand-in so the loop, critic, and eval runner work
    without a model server. It is not a score for any live model.
    """

    name = "scripted"

    def __init__(self, tasks: dict[str, Any]):
        self.tasks = tasks

    async def complete(self, messages: list[ChatMessage], tools: list[dict[str, Any]]) -> ModelResponse:
        del tools
        text = "\n".join(message.content for message in messages)
        task_id = _task_id(text)
        task = self.tasks.get(task_id)
        if task is None:
            return ModelResponse(content="{}", model=self.name)
        chosen = task.scripted_revised if "Critic rejected" in text else task.scripted_first
        return ModelResponse(content=chosen.model_dump_json(), model=self.name)


class OfficialBackend:
    """Chat Completions client for the evaluator-injected model endpoint.

    Reads MODEL_BASE_URL or OPENAI_BASE_URL, MODEL_API_KEY or OPENAI_API_KEY,
    and MODEL_NAME. Those variables are how the PLE kit configures model_api.
    """

    name = "official"

    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None):
        self.base_url = (base_url or os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.environ.get("MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.model = model or os.environ.get("MODEL_NAME") or ""
        self.timeout = float(os.environ.get("MODEL_TIMEOUT_SEC", "180"))

    async def complete(self, messages: list[ChatMessage], tools: list[dict[str, Any]]) -> ModelResponse:
        if not self.base_url or not self.api_key or not self.model:
            raise RuntimeError("official backend needs MODEL_BASE_URL, MODEL_API_KEY, and MODEL_NAME")
        url = self.base_url + "/chat/completions"
        body = chat_body(self.model, messages, tools)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        data = await _post_json(url, headers, body, self.timeout)
        return _from_openai(data, self.model)


class OllamaBackend:
    """Local Ollama chat adapter. Development only; the kit will not accept it for submission."""

    name = "ollama"

    def __init__(self, host: str | None = None, model: str | None = None):
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL") or os.environ.get("MODEL_NAME") or ""
        self.timeout = float(os.environ.get("MODEL_TIMEOUT_SEC", "180"))

    async def complete(self, messages: list[ChatMessage], tools: list[dict[str, Any]]) -> ModelResponse:
        if not self.model:
            raise RuntimeError("ollama backend needs OLLAMA_MODEL or MODEL_NAME")
        url = self.host + "/api/chat"
        body = {
            "model": self.model,
            "messages": to_openai_messages(messages),
            "tools": tools,
            "stream": False,
        }
        data = await _post_json(url, {"Content-Type": "application/json"}, body, self.timeout)
        message = data.get("message") or {}
        calls = []
        for index, call in enumerate(message.get("tool_calls") or []):
            function = call.get("function") or call
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            calls.append(
                ToolCall(
                    id=str(call.get("id") or f"ollama-{index}"),
                    name=str(function.get("name") or ""),
                    arguments=arguments if isinstance(arguments, dict) else {},
                )
            )
        prompt_tokens = int((data.get("prompt_eval_count") or 0))
        output_tokens = int((data.get("eval_count") or 0))
        return ModelResponse(
            content=str(message.get("content") or ""),
            tool_calls=calls,
            input_tokens=prompt_tokens,
            output_tokens=output_tokens,
            model=self.model,
        )


def chat_body(model: str, messages: list[ChatMessage], tools: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a Chat Completions body. Temperature is omitted; Claude rejects it."""
    body: dict[str, Any] = {
        "model": model,
        "messages": mark_claude_cache(to_openai_messages(messages), model),
        "tool_choice": "auto",
    }
    if tools:
        body["tools"] = tools
    effort = os.environ.get("REASONING_EFFORT")
    if effort:
        body["reasoning_effort"] = effort
    return body


def to_openai_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            converted.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content})
            continue
        if message.role == "assistant" and message.tool_calls:
            converted.append(
                {
                    "role": "assistant",
                    "content": message.content or None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                        }
                        for call in message.tool_calls
                    ],
                }
            )
            continue
        converted.append({"role": message.role, "content": message.content})
    return converted


def mark_claude_cache(messages: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    """Mark the system prompt and the newest text message so Claude can cache the prefix."""
    if "claude" not in model.lower():
        return messages
    out = [dict(message) for message in messages]
    indexes = [0]
    for index in range(len(out) - 1, -1, -1):
        if out[index].get("role") in {"system", "user", "assistant"} and isinstance(out[index].get("content"), str):
            indexes.append(index)
            break
    for index in set(indexes):
        content = out[index].get("content")
        if isinstance(content, str) and content:
            out[index]["content"] = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
    return out


def build_backend(kind: str | None = None, tasks: dict[str, Any] | None = None) -> ModelBackend:
    selected = (kind or os.environ.get("MODEL_BACKEND") or "scripted").strip().lower()
    if selected == "scripted":
        if tasks is None:
            from ple_harness.dataset import load_sample_tasks

            tasks = {task.id: task for task in load_sample_tasks()}
        return ScriptedBackend(tasks)
    if selected == "ollama":
        return OllamaBackend()
    if selected == "official":
        return OfficialBackend()
    raise ValueError(f"unknown MODEL_BACKEND {selected!r}")


def estimate_cost(input_tokens: int, output_tokens: int) -> float | None:
    """Return 0 when no tokens were used. Otherwise price only if the caller set rates.

    Rates are USD per million tokens in PRICE_INPUT_PER_MILLION and
    PRICE_OUTPUT_PER_MILLION. Missing rates stay null rather than a guessed price.
    """
    if input_tokens == 0 and output_tokens == 0:
        return 0.0
    raw_in = os.environ.get("PRICE_INPUT_PER_MILLION")
    raw_out = os.environ.get("PRICE_OUTPUT_PER_MILLION")
    if not raw_in or not raw_out:
        return None
    return (input_tokens / 1_000_000) * float(raw_in) + (output_tokens / 1_000_000) * float(raw_out)


async def _post_json(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> dict[str, Any]:
    delays = (0.0, 1.0, 2.0)
    last_error = "request failed"
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0)) as client:
        for attempt, delay in enumerate(delays):
            if delay:
                await asyncio.sleep(delay)
            try:
                response = await client.post(url, headers=headers, json=body)
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            if response.status_code in _RETRY_STATUS and attempt < len(delays) - 1:
                last_error = f"HTTP {response.status_code}"
                continue
            if response.status_code >= 400:
                detail = response.text[:300].replace("\n", " ")
                raise RuntimeError(f"model HTTP {response.status_code}: {detail}")
            return response.json()
    raise RuntimeError(last_error)


def _from_openai(data: dict[str, Any], model: str) -> ModelResponse:
    message = (data.get("choices") or [{}])[0].get("message") or {}
    calls: list[ToolCall] = []
    for index, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function") or {}
        arguments = function.get("arguments") or "{}"
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
        calls.append(
            ToolCall(
                id=str(call.get("id") or f"call-{index}"),
                name=str(function.get("name") or ""),
                arguments=arguments if isinstance(arguments, dict) else {},
            )
        )
    usage = data.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    return ModelResponse(
        content=str(message.get("content") or ""),
        tool_calls=calls,
        input_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
        cache_read_tokens=int(details.get("cached_tokens") or 0),
        model=str(data.get("model") or model),
    )


def _task_id(text: str) -> str:
    import re

    match = re.search(r"Task-Id:\s*([A-Za-z0-9_-]+)", text)
    return match.group(1) if match else ""
