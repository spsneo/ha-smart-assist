"""Mocked HTTP tests for OpenAI-compatible, Gemini, and Claude planner providers."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from custom_components.smart_assist.providers import (
    ClaudePlanner,
    GeminiPlanner,
    OpenAICompatPlanner,
    ProviderAuthError,
    ProviderUnavailableError,
)


class _FakeResp:
    def __init__(self, status: int, payload: Any, text: str = "") -> None:
        self.status = status
        self._payload = payload
        self._text = text

    async def json(self) -> Any:
        return self._payload

    async def text(self) -> str:
        return self._text

    async def __aenter__(self) -> _FakeResp:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


def _mock_session(resp: _FakeResp) -> MagicMock:
    session = MagicMock()
    session.post.return_value = resp
    return session


async def test_openai_compat_planner_success_and_auth_error() -> None:
    session = _mock_session(
        _FakeResp(
            200,
            {
                "model": "gemma4:e4b",
                "choices": [
                    {"message": {"content": '{"lane":"decline","reply":"Skipping."}'}}
                ],
                "usage": {
                    "prompt_tokens": 420,
                    "completion_tokens": 14,
                    "prompt_tokens_details": {"cached_tokens": 350},
                },
            },
        )
    )
    planner = OpenAICompatPlanner(
        session,
        base_url="http://localhost:11434/v1",
        model="gemma4:e4b",
        keep_alive="-1",
        reasoning_effort="none",
        extra_headers={"x-session-affinity": "home-123"},
    )
    res = await planner.plan("SYS", "USR")
    assert res.output.lane == "decline"
    assert res.usage.cached_tokens == 350
    assert session.post.call_args.kwargs["json"]["reasoning_effort"] == "none"
    assert session.post.call_args.kwargs["headers"]["x-session-affinity"] == "home-123"
    await planner.async_close()

    bad = OpenAICompatPlanner(
        _mock_session(_FakeResp(401, {}, "Unauthorized")),
        base_url="http://localhost:11434/v1",
        model="gemma4:e4b",
    )
    with pytest.raises(ProviderAuthError):
        await bad.plan("SYS", "USR")


async def test_gemini_planner_interactions_payload_and_response() -> None:
    session = _mock_session(
        _FakeResp(
            200,
            {
                "model": "gemini-3.5-flash-lite",
                "steps": [
                    {"type": "thought", "signature": "abc"},
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": '{"lane":"qa","qa":{"answer":"432."}}',
                            }
                        ],
                    },
                ],
                "usage": {
                    "total_input_tokens": 500,
                    "total_output_tokens": 12,
                    "total_cached_tokens": 400,
                },
            },
        )
    )
    planner = GeminiPlanner(session, api_key="k-test")
    res = await planner.plan("SYS", "USR")
    assert res.output.lane == "qa"
    assert res.usage.cached_tokens == 400

    # Verify May 2026 Interactions REST format (no deprecated response_mime_type).
    call_kwargs = session.post.call_args.kwargs
    body = call_kwargs["json"]
    assert "response_mime_type" not in body
    assert body["store"] is False
    assert body["response_format"]["type"] == "text"
    assert body["response_format"]["mime_type"] == "application/json"
    assert body["generation_config"]["thinking_level"] == "minimal"
    assert call_kwargs["headers"]["Api-Revision"] == "2026-05-20"

    bad = GeminiPlanner(
        _mock_session(_FakeResp(400, {}, "API_KEY_INVALID")), api_key="bad"
    )
    with pytest.raises(ProviderAuthError):
        await bad.plan("SYS", "USR")


async def test_claude_planner_tool_use_and_caching() -> None:
    session = _mock_session(
        _FakeResp(
            200,
            {
                "model": "claude-haiku-4-5",
                "content": [
                    {
                        "type": "tool_use",
                        "name": "emit_plan",
                        "input": {"lane": "refuse", "reply": "Cannot unlock doors."},
                    }
                ],
                "usage": {
                    "input_tokens": 520,
                    "output_tokens": 18,
                    "cache_read_input_tokens": 450,
                },
            },
        )
    )
    planner = ClaudePlanner(session, api_key="k-test")
    res = await planner.plan("SYS", "USR")
    assert res.output.lane == "refuse"
    assert res.usage.cached_tokens == 450
    body = session.post.call_args.kwargs["json"]
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}

    bad = ClaudePlanner(_mock_session(_FakeResp(500, {}, "boom")), api_key="k")
    with pytest.raises(ProviderUnavailableError):
        await bad.plan("SYS", "USR")


async def test_gemini_qa_web_search_and_free_tier_fallback() -> None:
    from custom_components.smart_assist.providers import GeminiQaProvider

    # First call with google_search returns 400 (free tier no grounding);
    # provider transparently retries without tools and succeeds!
    session = MagicMock()
    session.post.side_effect = [
        _FakeResp(400, {}, "Google Search grounding is not enabled for this project"),
        _FakeResp(
            200,
            {
                "model": "gemini-3.5-flash-lite",
                "steps": [
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": "Diwali is in November."}],
                    }
                ],
                "usage": {"total_input_tokens": 50, "total_output_tokens": 8},
            },
        ),
    ]
    qa = GeminiQaProvider(session, api_key="k-test", allow_web_search=True)
    reply = await qa.answer("SYS", "When is Diwali?", web_search=True)
    assert reply.text == "Diwali is in November."
    assert reply.used_web_search is False
    assert session.post.call_count == 2
    assert "tools" in session.post.call_args_list[0].kwargs["json"]
    assert "tools" not in session.post.call_args_list[1].kwargs["json"]

    # Invalid API key 400 raises ProviderAuthError immediately without retrying.
    bad_session = _mock_session(_FakeResp(400, {}, "API_KEY_INVALID"))
    bad_qa = GeminiQaProvider(bad_session, api_key="bad", allow_web_search=True)
    with pytest.raises(ProviderAuthError):
        await bad_qa.answer("SYS", "hi", web_search=True)
    assert bad_session.post.call_count == 1


async def test_openai_and_claude_qa_and_registry() -> None:
    from custom_components.smart_assist.const import (
        PROVIDER_CLAUDE,
        PROVIDER_GEMINI,
        PROVIDER_OPENAI_COMPAT,
        PROVIDER_OPENROUTER,
        PROVIDER_SARVAM,
    )
    from custom_components.smart_assist.providers import (
        ClaudeQaProvider,
        OpenAICompatQaProvider,
        build_planner,
        build_qa_provider,
    )
    from custom_components.smart_assist.providers.registry import (
        resolve_gemini_thinking,
        resolve_reasoning_effort,
    )

    assert (
        resolve_reasoning_effort(PROVIDER_SARVAM, "deepseekv4.1-flash-1214", "auto")
        == "none"
    )
    assert resolve_reasoning_effort(PROVIDER_SARVAM, "gemma4", "auto") is None
    assert resolve_reasoning_effort(PROVIDER_OPENROUTER, "deepseek/x", "auto") == "none"
    assert resolve_gemini_thinking("gemini-3.5-flash-lite", "auto") == "minimal"
    assert resolve_gemini_thinking("gemini-3.8-flash", "auto") == "low"
    assert resolve_gemini_thinking("gemma-4-26b-a4b-it", "auto") is None

    dummy = MagicMock()
    for pkey in (
        PROVIDER_SARVAM,
        PROVIDER_GEMINI,
        PROVIDER_OPENROUTER,
        PROVIDER_CLAUDE,
        PROVIDER_OPENAI_COMPAT,
    ):
        assert build_planner(dummy, provider_key=pkey, api_key="k") is not None
        assert build_qa_provider(dummy, provider_key=pkey, api_key="k") is not None

    oai_session = _mock_session(
        _FakeResp(
            200,
            {
                "model": "deepseekv4.1-flash-1214",
                "choices": [{"message": {"content": "Air quality is good."}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 6},
            },
        )
    )
    oai_qa = OpenAICompatQaProvider(
        oai_session,
        base_url="https://api.sarvam.ai/v2",
        model="deepseekv4.1-flash-1214",
        api_key="k",
        reasoning_effort="none",
    )
    oai_reply = await oai_qa.answer("SYS", "USR")
    assert oai_reply.text == "Air quality is good."

    claude_session = _mock_session(
        _FakeResp(
            200,
            {
                "model": "claude-haiku-4-5",
                "content": [{"type": "text", "text": "24 degrees Celsius."}],
                "usage": {"input_tokens": 30, "output_tokens": 5},
            },
        )
    )
    c_qa = ClaudeQaProvider(claude_session, api_key="k")
    c_reply = await c_qa.answer("SYS", "USR")
    assert c_reply.text == "24 degrees Celsius."
