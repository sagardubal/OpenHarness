"""Alfred fork, 0.1.9.post4: `effort` reaches Anthropic as `output_config`, and a refusal is a turn.

Both are opt-in or additive: a request with no effort sends exactly what it sent before, and an
ordinary reply completes exactly as before (with `stop_reason` now carried alongside).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from openharness.api.client import (
    AnthropicApiClient,
    ApiMessageCompleteEvent,
    ApiMessageRequest,
)
from openharness.api.usage import UsageSnapshot
from openharness.config.settings import PermissionSettings
from openharness.engine.messages import ConversationMessage, TextBlock
from openharness.engine.query_engine import QueryEngine
from openharness.engine.stream_events import AssistantTurnComplete, ErrorEvent
from openharness.permissions import PermissionChecker
from openharness.tools.base import ToolRegistry


class _Stream:
    def __init__(self, final: Any) -> None:
        self._final = final

    async def __aenter__(self) -> _Stream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def __aiter__(self) -> _Stream:
        return self

    async def __anext__(self) -> Any:
        raise StopAsyncIteration

    async def get_final_message(self) -> Any:
        return self._final


class _RecordingMessages:
    def __init__(self, final: Any) -> None:
        self.params: list[dict[str, Any]] = []
        self._final = final

    def stream(self, **params: Any) -> _Stream:
        self.params.append(params)
        return _Stream(self._final)


def _client(final: Any) -> tuple[AnthropicApiClient, _RecordingMessages]:
    client = AnthropicApiClient(api_key="test")
    recorder = _RecordingMessages(final)
    client._client = SimpleNamespace(messages=recorder)  # type: ignore[assignment]
    return client, recorder


def _final(stop_reason: str, text: str = "") -> Any:
    content = [SimpleNamespace(type="text", text=text)] if text else []
    usage = SimpleNamespace(
        input_tokens=3, output_tokens=2, cache_read_input_tokens=0, cache_creation_input_tokens=0
    )
    return SimpleNamespace(content=content, usage=usage, stop_reason=stop_reason)


async def _drain(client: AnthropicApiClient, request: ApiMessageRequest) -> list[Any]:
    return [event async for event in client.stream_message(request)]


def _request(**extra: Any) -> ApiMessageRequest:
    return ApiMessageRequest(
        model="claude-opus-5-5",
        messages=[ConversationMessage(role="user", content=[TextBlock(text="hi")])],
        **extra,
    )


@pytest.mark.asyncio
async def test_effort_is_sent_as_output_config() -> None:
    client, recorder = _client(_final("end_turn", "ok"))
    await _drain(client, _request(effort="low"))
    assert recorder.params[0]["output_config"] == {"effort": "low"}


@pytest.mark.asyncio
async def test_no_effort_sends_no_output_config() -> None:
    client, recorder = _client(_final("end_turn", "ok"))
    await _drain(client, _request())
    assert "output_config" not in recorder.params[0]


@pytest.mark.asyncio
async def test_the_client_reports_a_refusal_stop_reason() -> None:
    client, _ = _client(_final("refusal"))
    events = await _drain(client, _request())
    complete = [e for e in events if isinstance(e, ApiMessageCompleteEvent)]
    assert complete[0].stop_reason == "refusal"


class _Scripted:
    """Returns one fixed completion and records the request it was given."""

    def __init__(self, message: ConversationMessage, stop_reason: str | None) -> None:
        self.requests: list[ApiMessageRequest] = []
        self._message = message
        self._stop_reason = stop_reason

    async def stream_message(self, request: ApiMessageRequest):  # type: ignore[no-untyped-def]
        self.requests.append(request)
        yield ApiMessageCompleteEvent(
            message=self._message,
            usage=UsageSnapshot(input_tokens=1, output_tokens=1),
            stop_reason=self._stop_reason,
        )


def _engine(api: _Scripted, tmp_path: Any, **extra: Any) -> QueryEngine:
    return QueryEngine(
        api_client=api,
        tool_registry=ToolRegistry(),
        permission_checker=PermissionChecker(PermissionSettings()),
        cwd=tmp_path,
        model="claude-opus-5-5",
        system_prompt="be brief",
        **extra,
    )


@pytest.mark.asyncio
async def test_the_engine_passes_its_effort_to_every_request(tmp_path: Any) -> None:
    api = _Scripted(ConversationMessage(role="assistant", content=[TextBlock(text="ok")]), None)
    engine = _engine(api, tmp_path, effort="medium")
    [event async for event in engine.submit_message("hi")]
    assert [request.effort for request in api.requests] == ["medium"]


@pytest.mark.asyncio
async def test_an_empty_refusal_is_a_completed_turn_not_an_empty_message_error(
    tmp_path: Any,
) -> None:
    api = _Scripted(ConversationMessage(role="assistant", content=[]), "refusal")
    events = [event async for event in _engine(api, tmp_path).submit_message("hi")]
    complete = [e for e in events if isinstance(e, AssistantTurnComplete)]
    assert [e.stop_reason for e in complete] == ["refusal"]
    assert not [e for e in events if isinstance(e, ErrorEvent)]


@pytest.mark.asyncio
async def test_an_ordinary_turn_carries_its_stop_reason(tmp_path: Any) -> None:
    api = _Scripted(
        ConversationMessage(role="assistant", content=[TextBlock(text="done")]), "end_turn"
    )
    events = [event async for event in _engine(api, tmp_path).submit_message("hi")]
    complete = [e for e in events if isinstance(e, AssistantTurnComplete)]
    assert [e.stop_reason for e in complete] == ["end_turn"]
