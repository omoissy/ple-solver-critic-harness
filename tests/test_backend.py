from ple_harness.backend import chat_body, estimate_cost, mark_claude_cache
from ple_harness.models import ChatMessage


def test_chat_body_omits_temperature(monkeypatch):
    monkeypatch.delenv("REASONING_EFFORT", raising=False)
    body = chat_body("gemini-3.8-flash", [ChatMessage(role="user", content="hi")], [])
    assert "temperature" not in body
    assert body["tool_choice"] == "auto"
    assert "tools" not in body


def test_reasoning_effort_is_opt_in(monkeypatch):
    monkeypatch.setenv("REASONING_EFFORT", "high")
    body = chat_body("gemini-3.8-flash", [ChatMessage(role="user", content="hi")], [])
    assert body["reasoning_effort"] == "high"


def test_claude_cache_breakpoint():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
    ]
    marked = mark_claude_cache(messages, "claude-opus-5-5")
    assert marked[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert marked[1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    untouched = mark_claude_cache(messages, "gemini-3.8-flash")
    assert untouched[0]["content"] == "system"


def test_cost_is_zero_without_tokens_and_null_without_rates(monkeypatch):
    monkeypatch.delenv("PRICE_INPUT_PER_MILLION", raising=False)
    monkeypatch.delenv("PRICE_OUTPUT_PER_MILLION", raising=False)
    assert estimate_cost(0, 0) == 0.0
    assert estimate_cost(10, 5) is None
    monkeypatch.setenv("PRICE_INPUT_PER_MILLION", "2")
    monkeypatch.setenv("PRICE_OUTPUT_PER_MILLION", "4")
    assert estimate_cost(1_000_000, 500_000) == 4.0
