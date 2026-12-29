"""Google Gemini planner via the Interactions REST API.

Targets gemini-3.5-flash-lite with thinking_level="minimal" and structured JSON
output via response_format (Api-Revision: 2026-05-20). Zero SDK dependencies.
"""

from __future__ import annotations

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

INTERACTIONS_URL: Final = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION: Final = "2026-05-20"
DEFAULT_MODEL: Final = "gemini-3.5-flash-lite"

_DEFAULT_TIMEOUT = aiohttp.ClientTimeout(total=10.0)
_BAD_KEY_MARKS: Final = ("API_KEY_INVALID", "API key not valid")


def _extract_text(data: dict[str, Any]) -> str:
    """Pull the final text output from an Interactions API REST response."""
    if isinstance(text := data.get("output_text"), str) and text.strip():
        return text
    # Api-Revision 2026-05-20 returns model outputs inside steps[].content[].
    steps = data.get("steps")
    if isinstance(steps, list):
        for step in reversed(steps):
            if not isinstance(step, dict) or step.get("type") != "model_output":
                continue
            content = step.get("content")
            if isinstance(content, list):
                for part in reversed(content):
                    if (
                        isinstance(part, dict)
                        and part.get("type") == "text"
                        and isinstance(t := part.get("text"), str)
                        and t.strip()
                    ):
                        return t
    outputs = data.get("outputs")
    if isinstance(outputs, list):
        for item in reversed(outputs):
            if (
                isinstance(item, dict)
                and isinstance(t := item.get("text"), str)
                and t.strip()
            ):
                return t
    raise ProviderUnavailableError("No text output in Gemini Interactions response")


class GeminiPlanner:
    """Calls POST /v1beta/interactions with structured JSON output."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        api_key: str,
        model: str = DEFAULT_MODEL,
        thinking_level: str | None = "minimal",
        max_output_tokens: int = 512,
        timeout: aiohttp.ClientTimeout = _DEFAULT_TIMEOUT,
    ) -> None:
        self._session = session
        self._api_key = api_key
        self._model = model
        self._thinking_level = thinking_level
        self._max_output_tokens = max_output_tokens
        self._timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
            "Api-Revision": API_REVISION,
        }

    def _body(self, system: str, user: str) -> dict[str, Any]:
        gen_cfg: dict[str, Any] = {"max_output_tokens": self._max_output_tokens}
        if self._thinking_level:
            gen_cfg["thinking_level"] = self._thinking_level
        return {
            "model": self._model,
            "system_instruction": system,
            "input": user,
            # Stateless call avoids ~2.8 s of server-side persistence overhead.
            "store": False,
            "generation_config": gen_cfg,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": PLANNER_JSON_SCHEMA,
            },
        }

    async def plan(self, system: str, user: str) -> PlannerResponse:
        started = time.monotonic()
        try:
            async with self._session.post(
                INTERACTIONS_URL,
                json=self._body(system, user),
                headers=self._headers(),
                timeout=self._timeout,
            ) as resp:
                if resp.status != 200:
                    reply = await resp.text()
                    if resp.status in (401, 403) or any(
                        m in reply for m in _BAD_KEY_MARKS
                    ):
                        raise ProviderAuthError(reply)
                    raise ProviderUnavailableError(f"HTTP {resp.status}: {reply}")
                data = await resp.json()
        except TimeoutError as err:
            raise ProviderUnavailableError("Gemini planner timed out") from err
        except aiohttp.ClientError as err:
            raise ProviderUnavailableError(str(err)) from err

        latency_ms = round((time.monotonic() - started) * 1000, 1)
        try:
            raw_text = _extract_text(data)
            output = parse_planner_output(raw_text)
            usage = data.get("usage") or {}
            return PlannerResponse(
                output=output,
                usage=PlanUsage(
                    input_tokens=int(usage.get("total_input_tokens", 0)),
                    output_tokens=int(usage.get("total_output_tokens", 0)),
                    cached_tokens=int(usage.get("total_cached_tokens", 0)),
                ),
                model=data.get("model") or self._model,
                latency_ms=latency_ms,
                raw_text=raw_text,
            )
        except (KeyError, TypeError, ValueError, SchemaError) as err:
            raise ProviderUnavailableError(
                f"Malformed Gemini planner response: {err}"
            ) from err

    async def async_close(self) -> None:
        return
