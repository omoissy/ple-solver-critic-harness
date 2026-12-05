"""Pydantic models for protocol payloads, solver messages, and critic verdicts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Limits(_Model):
    agent_timeout_sec: float | None = None
    exec_timeout_sec: int = 600
    max_output_bytes: int = 100_000
    max_write_bytes: int = 10_000_000


class McpServer(_Model):
    name: str
    url: str
    transport: str = "streamable-http"


class TaskFrame(_Model):
    type: Literal["task"] = "task"
    protocol: int = 1
    session: str
    instruction: str
    workdir: str = "/app"
    limits: Limits = Field(default_factory=Limits)
    mcp_servers: list[McpServer] = Field(default_factory=list)


class Quantity(_Model):
    name: str
    value: float
    unit: str


class Derivation(_Model):
    name: str
    expression: str
    inputs: dict[str, Quantity]
    result: Quantity
    tolerance: float = 1e-6


class Balance(_Model):
    kind: Literal[
        "mass",
        "volume",
        "volumetric_flow",
        "mass_flow",
        "energy",
        "power",
        "charge",
        "current",
        "momentum",
    ]
    inflows: list[Quantity]
    outflows: list[Quantity]
    accumulation: Quantity | None = None
    tolerance: float = 1e-3


class BoundSpec(_Model):
    name: str
    value: float
    unit: str
    minimum: float | None = None
    maximum: float | None = None


class FormatSpec(_Model):
    kind: Literal["json", "csv", "markdown", "text"] = "json"
    required_keys: list[str] = Field(default_factory=list)
    unit_key: str | None = None
    value_units: dict[str, str] = Field(default_factory=dict)


class Solution(_Model):
    summary: str
    deliverable_path: str
    deliverable_text: str
    quantities: list[Quantity] = Field(default_factory=list)
    derivations: list[Derivation] = Field(default_factory=list)
    balances: list[Balance] = Field(default_factory=list)
    bounds: list[BoundSpec] = Field(default_factory=list)
    format_spec: FormatSpec = Field(default_factory=FormatSpec)


class CriticCheck(_Model):
    name: str
    passed: bool
    detail: str


class CriticVerdict(_Model):
    passed: bool
    checks: list[CriticCheck] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class ToolCall(_Model):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(_Model):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None


class ModelResponse(_Model):
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    model: str = ""


class ParsedTask(_Model):
    task_id: str
    instruction: str
    deliverable_path: str | None = None
    givens: list[Quantity] = Field(default_factory=list)
    illustrative: bool = False


class ReferenceCheck(_Model):
    key: str
    value: float
    unit: str
    tolerance: float = 0.01


class RunResult(_Model):
    task_id: str
    phases: list[str] = Field(default_factory=list)
    final_message: str = ""
    deliverable_path: str = ""
    deliverable_text: str = ""
    wrote_file: bool = False
    solution: Solution | None = None
    verdicts: list[CriticVerdict] = Field(default_factory=list)
    retries: int = 0
    critic_enabled: bool = True
    elapsed_sec: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float | None = None
    logs: list[str] = Field(default_factory=list)
