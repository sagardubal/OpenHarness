"""Usage reporting on tool-carrying requests — the Alfred fork's one divergence from upstream.

Upstream removed ``stream_options={"include_usage": True}`` from every request that carried
tools, to work around Kimi/Moonshot. An agent loop sends tools on nearly every turn, so no
OpenAI-compatible provider ever reported usage. These tests pin the narrowed workaround: every
other model keeps ``stream_options``; Kimi and Moonshot still lose it.
"""

from __future__ import annotations

from typing import Any

import pytest

import openharness.api.openai_client as openai_client
from openharness.api.client import ApiMessageRequest
from openharness.api.openai_client import OpenAICompatibleClient

TOOL = {
    "name": "alfred_search",
    "description": "Search Alfred's records",
    "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}},
}


class _NoChunks:
    def __aiter__(self) -> "_NoChunks":
        return self

    async def __anext__(self) -> Any:
        raise StopAsyncIteration


class _RecordingCompletions:
    def __init__(self) -> None:
        self.params: dict[str, Any] | None = None

    async def create(self, **params: Any) -> _NoChunks:
        self.params = params
        return _NoChunks()


def _client_recording_params() -> tuple[OpenAICompatibleClient, _RecordingCompletions]:
    client = OpenAICompatibleClient("test-key")
    completions = _RecordingCompletions()
    client._client = type("Stub", (), {"chat": type("Chat", (), {"completions": completions})()})()
    return client, completions


async def _sent_params(model: str, *, tools: list[dict[str, Any]]) -> dict[str, Any]:
    client, completions = _client_recording_params()
    request = ApiMessageRequest(model=model, messages=[], system_prompt="hi", tools=tools)
    try:
        async for _ in client._stream_once(request):
            pass
    except Exception:
        # An empty stream may end in an error building the final message; only the request
        # that was sent matters here.
        pass
    assert completions.params is not None, "the request was never sent"
    return completions.params


def test_this_is_the_forked_module() -> None:
    assert hasattr(openai_client, "_needs_reasoning_content_workaround")


@pytest.mark.parametrize("model", ["gpt-4o", "gpt-3.5-turbo-0125", "qwen3:14b", "wizardlm-uncensored:latest"])
async def test_a_tool_carrying_request_still_asks_for_usage(model: str) -> None:
    params = await _sent_params(model, tools=[TOOL])
    assert "tools" in params
    assert params.get("stream_options") == {"include_usage": True}


@pytest.mark.parametrize("model", ["kimi-k2-instruct", "moonshot-v1-8k", "Kimi-Latest"])
async def test_kimi_and_moonshot_keep_the_upstream_workaround(model: str) -> None:
    params = await _sent_params(model, tools=[TOOL])
    assert "tools" in params
    assert "stream_options" not in params


async def test_a_request_without_tools_is_unchanged() -> None:
    params = await _sent_params("kimi-k2-instruct", tools=[])
    assert params.get("stream_options") == {"include_usage": True}


# --------------------------------------------------------------------------- token limit field

from openharness.api.openai_client import _token_limit_param_for_model  # noqa: E402


@pytest.mark.parametrize(
    "model",
    ["gpt-5", "gpt-5-mini", "gpt-6-astra", "gpt-7", "GPT-6", "openai/gpt-6-astra",
     "o1", "o3-mini", "o4-mini", "o5"],
)
def test_newer_generations_use_max_completion_tokens(model: str) -> None:
    assert _token_limit_param_for_model(model, 100) == {"max_completion_tokens": 100}


@pytest.mark.parametrize(
    "model",
    ["gpt-4o", "gpt-4.1-mini", "gpt-3.5-turbo-0125", "qwen3:14b", "wizardlm-uncensored:latest",
     "ollama/llama3", "kimi-k2-instruct", "omni-model"],
)
def test_older_and_other_models_keep_max_tokens(model: str) -> None:
    assert _token_limit_param_for_model(model, 100) == {"max_tokens": 100}
