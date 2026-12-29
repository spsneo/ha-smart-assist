"""Anthropic Claude planner via the Messages REST API.

Uses ephemeral prompt caching on the static HomeTree system block and a forced
single tool call (`emit_plan`) constrained to PLANNER_JSON_SCHEMA.
"""

from __future__ import annotations

import json
import time
from typing import Any, Final

import aiohttp

from ..core.schema import (
    PLANNER_JSON_SCHEMA,
    PlannerResponse,
    PlanUsage,
    SchemaError,
    parse_planner_output,
)
from .base import ProviderAuthError, ProviderUnavailableError

MESSAGES_URL: Final = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION: Final = "2023-06-01"
DEFAULT_MODEL: Final = "claude-haiku-4-5"
_TOOL_NAME: Final = "emit_plan"

_DEFAULT_TIMEOUT = aiohttp.ClientTimeout(total=10.0)


class ClaudePlanner:
    """Calls POST /v1/messages with prompt caching and forced schema tool output."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        api_key: str,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 512,
        timeout: aiohttp.ClientTimeout = _DEFAULT_TIMEOUT,
    ) -> None:
        self._session = session
        self._api_key = api_key
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        }

    def _body(self, system: str, user: str) -> dict[str, Any]:
        return {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "temperature": 0.0,
            "system": [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "tools": [
                {
                    "name": _TOOL_NAME,
                    "description": "Emit the structured Smart Assist voice plan.",
                    "input_schema": PLANNER_JSON_SCHEMA,
                }
            ],
            "tool_choice": {"type": "tool", "name": _TOOL_NAME},
            "messages": [{"role": "user", "content": user}],
        }

    async def plan(self, system: str, user: str) -> PlannerResponse:
        started = time.monotonic()
        try:
            async with self._session.post(
                MESSAGES_URL,
                json=self._body(system, user),
                headers=self._headers(),
                timeout=self._timeout,
            ) as resp:
                if resp.status in (401, 403):
                    raise ProviderAuthError(await resp.text())
                if resp.status != 200:
                    raise ProviderUnavailableError(
                        f"HTTP {resp.status}: {await resp.text()}"
                    )
                data = await resp.json()
        except TimeoutError as err:
            raise ProviderUnavailableError("Claude planner timed out") from err
        except aiohttp.ClientError as err:
            raise ProviderUnavailableError(str(err)) from err

        latency_ms = round((time.monotonic() - started) * 1000, 1)
        try:
            tool_input: dict[str, Any] | None = None
            for block in data.get("content", []):
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_use"
                    and block.get("name") == _TOOL_NAME
                    and isinstance(block.get("input"), dict)
                ):
                    tool_input = block["input"]
                    break
            if tool_input is None:
                raise ProviderUnavailableError("No emit_plan tool_use in Claude response")
            output = parse_planner_output(tool_input)
            usage = data.get("usage") or {}
            return PlannerResponse(
                output=output,
                usage=PlanUsage(
                    input_tokens=int(usage.get("input_tokens", 0)),
                    output_tokens=int(usage.get("output_tokens", 0)),
                    cached_tokens=int(usage.get("cache_read_input_tokens", 0)),
                ),
                model=data.get("model") or self._model,
                latency_ms=latency_ms,
                raw_text=json.dumps(tool_input, ensure_ascii=False),
            )
        except (KeyError, TypeError, ValueError, SchemaError) as err:
            raise ProviderUnavailableError(
                f"Malformed Claude planner response: {err}"
            ) from err

    async def async_close(self) -> None:
        return
