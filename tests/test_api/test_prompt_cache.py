"""Prompt-cache markup for Anthropic requests, and provider-neutral cache usage."""

from __future__ import annotations

from types import SimpleNamespace

from openharness.api.client import _mark_cache_breakpoints
from openharness.api.openai_client import _openai_usage
from openharness.api.usage import UsageSnapshot
from openharness.engine.cost_tracker import CostTracker


def _params() -> dict:
    return {
        "system": "be brief",
        "tools": [{"name": "a"}, {"name": "b"}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hm"},
                    {"type": "tool_use", "id": "1", "name": "a", "input": {}},
                ],
            },
        ],
    }


def test_marks_last_tool_system_and_the_last_cacheable_block() -> None:
    params = _params()
    original_tools = params["tools"]
    _mark_cache_breakpoints(params, "5m")

    assert params["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in params["tools"][0]
    assert params["system"] == [
        {"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral"}}
    ]
    tail = params["messages"][-1]["content"]
    assert "cache_control" not in tail[0], "a thinking block cannot carry the marker"
    assert tail[1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in original_tools[-1], "the shared tool list is never mutated"


def test_one_hour_ttl_is_carried() -> None:
    params = _params()
    _mark_cache_breakpoints(params, "1h")
    assert params["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_string_message_content_becomes_a_cacheable_text_block() -> None:
    params = {"system": "s", "messages": [{"role": "user", "content": "hello"}]}
    _mark_cache_breakpoints(params, "5m")
    assert params["messages"][0]["content"] == [
        {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}
    ]


def test_openai_prompt_tokens_are_split_into_uncached_and_cached() -> None:
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=50,
        prompt_tokens_details=SimpleNamespace(cached_tokens=800),
    )
    assert _openai_usage(usage) == {
        "input_tokens": 200,
        "output_tokens": 50,
        "cache_read_input_tokens": 800,
    }


def test_a_provider_without_cache_detail_reports_zero_cached() -> None:
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2, prompt_tokens_details=None)
    assert _openai_usage(usage)["cache_read_input_tokens"] == 0


def test_cost_tracker_sums_cache_counters() -> None:
    tracker = CostTracker()
    tracker.add(UsageSnapshot(input_tokens=1, cache_read_input_tokens=5, cache_creation_input_tokens=7))
    tracker.add(UsageSnapshot(input_tokens=2, cache_read_input_tokens=6))
    assert (tracker.total.cache_read_input_tokens, tracker.total.cache_creation_input_tokens) == (11, 7)
