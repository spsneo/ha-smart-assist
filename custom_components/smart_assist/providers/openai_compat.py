"""OpenAI-compatible HTTP planner (Ollama, llama-server, mlx-lm, OpenAI, Groq).

Uses strict JSON Schema response_format so GGUF grammar engines (Ollama and
llama.cpp) guarantee valid compact JSON with zero markdown wrappers.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import aiohttp

from ..core.schema import (
    PLANNER_JSON_SCHEMA,
    PlannerResponse,
    PlanUsage,
    SchemaError,
    parse_planner_output,
)
from .base import ProviderAuthError, ProviderUnavailableError

_DEFAULT_TIMEOUT = aiohttp.ClientTimeout(total=15.0)


class OpenAICompatPlanner:
    """Calls POST <base_url>/chat/completions using an aiohttp.ClientSession."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: aiohttp.ClientTimeout = _DEFAULT_TIMEOUT,
        max_tokens: int = 384,
        temperature: float = 0.0,
        keep_alive: str | None = None,
        reasoning_effort: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self._session = session
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._keep_alive = keep_alive
        self._reasoning_effort = reasoning_effort
        self._extra_headers = dict(extra_headers or {})

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _body(self, system: str, user: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "smart_assist_plan",
                    "strict": True,
                    "schema": PLANNER_JSON_SCHEMA,
                },
            },
        }
        if self._keep_alive is not None:
            body["keep_alive"] = self._keep_alive
        if self._reasoning_effort is not None:
            body["reasoning_effort"] = self._reasoning_effort
        return body

    async def plan(self, system: str, user: str) -> PlannerResponse:
        started = time.monotonic()
        try:
            async with self._session.post(
                self._url,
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
            raise ProviderUnavailableError("Planner request timed out") from err
        except aiohttp.ClientError as err:
            raise ProviderUnavailableError(str(err)) from err

        latency_ms = round((time.monotonic() - started) * 1000, 1)
        try:
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ProviderUnavailableError("Empty planner message content")
            output = parse_planner_output(content)
            usage = data.get("usage") or {}
            prompt_details = usage.get("prompt_tokens_details") or {}
            return PlannerResponse(
                output=output,
                usage=PlanUsage(
                    input_tokens=int(usage.get("prompt_tokens", 0)),
                    output_tokens=int(usage.get("completion_tokens", 0)),
                    cached_tokens=int(prompt_details.get("cached_tokens", 0)),
                ),
                model=data.get("model") or self._model,
                latency_ms=latency_ms,
                raw_text=content,
            )
        except (KeyError, IndexError, TypeError, ValueError, SchemaError) as err:
            raise ProviderUnavailableError(f"Malformed planner response: {err}") from err

    async def async_close(self) -> None:
        return
