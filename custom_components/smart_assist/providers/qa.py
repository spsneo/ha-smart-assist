"""Tier 2 Q&A and grounded sensor-summary providers.

Used ONLY on-demand when:
1. Basic voice Q&A needs live web search (e.g. "When is Diwali this year?") or
   cloud world knowledge, or
2. A rich multi-sensor summary (e.g. "How is the air quality at home?") benefits
   from a 1-2 sentence natural synthesis strictly grounded in real HA readings.

All calls enforce a strict timeout and cap output to crisp voice length.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import aiohttp

from ..core.schema import PlanUsage
from .base import ProviderAuthError, ProviderUnavailableError
from .claude import ANTHROPIC_VERSION, MESSAGES_URL
from .gemini import API_REVISION, INTERACTIONS_URL, _extract_text

_DEFAULT_QA_TIMEOUT = aiohttp.ClientTimeout(total=10.0)
_BAD_GEMINI_KEY = ("API_KEY_INVALID", "API key not valid")


@dataclass(frozen=True, slots=True)
class QaReply:
    text: str
    usage: PlanUsage = field(default_factory=PlanUsage)
    model: str | None = None
    latency_ms: float = 0.0
    used_web_search: bool = False


class QaProvider(Protocol):
    """Generates a concise 1-2 sentence spoken reply for Tier 2."""

    async def answer(
        self, system: str, user: str, *, web_search: bool = False
    ) -> QaReply:
        """Produce a concise spoken answer."""

    async def async_close(self) -> None:
        """Release any owned resources."""


class GeminiQaProvider:
    """Gemini Interactions API Tier 2 responder with optional Google Search grounding."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        thinking_level: str | None = "minimal",
        allow_web_search: bool = True,
        timeout: aiohttp.ClientTimeout = _DEFAULT_QA_TIMEOUT,
    ) -> None:
        self._session = session
        self._api_key = api_key
        self._model = model
        self._thinking_level = thinking_level
        self._allow_web_search = allow_web_search
        self._timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
            "Api-Revision": API_REVISION,
        }

    def _body(self, system: str, user: str, *, with_search: bool) -> dict[str, Any]:
        gen_cfg: dict[str, Any] = {"max_output_tokens": 180}
        if self._thinking_level and not self._model.startswith("gemma-"):
            gen_cfg["thinking_level"] = self._thinking_level
        body: dict[str, Any] = {
            "model": self._model,
            "system_instruction": system,
            "input": user,
            "store": False,
            "generation_config": gen_cfg,
        }
        if (
            with_search
            and self._allow_web_search
            and not self._model.startswith("gemma-")
        ):
            body["tools"] = [{"type": "google_search"}]
        return body

    async def _post(self, body: dict[str, Any]) -> tuple[int, Any, str]:
        try:
            async with self._session.post(
                INTERACTIONS_URL,
                json=body,
                headers=self._headers(),
                timeout=self._timeout,
            ) as resp:
                if resp.status != 200:
                    return resp.status, None, await resp.text()
                return 200, await resp.json(), ""
        except TimeoutError as err:
            raise ProviderUnavailableError("Tier 2 Gemini request timed out") from err
        except aiohttp.ClientError as err:
            raise ProviderUnavailableError(str(err)) from err

    async def answer(
        self, system: str, user: str, *, web_search: bool = False
    ) -> QaReply:
        started = time.monotonic()
        use_search = (
            web_search and self._allow_web_search and not self._model.startswith("gemma-")
        )
        status, data, err_text = await self._post(
            self._body(system, user, with_search=use_search)
        )
        # Gracefully fall back without Google Search if a Free-Tier project
        # rejects grounding (HTTP 400/403 without an invalid-key marker).
        if (
            status in (400, 403)
            and use_search
            and not any(m in err_text for m in _BAD_GEMINI_KEY)
        ):
            use_search = False
            status, data, err_text = await self._post(
                self._body(system, user, with_search=False)
            )

        if status != 200:
            if status in (401, 403) or any(m in err_text for m in _BAD_GEMINI_KEY):
                raise ProviderAuthError(err_text)
            raise ProviderUnavailableError(f"HTTP {status}: {err_text}")

        latency_ms = round((time.monotonic() - started) * 1000, 1)
        text = _extract_text(data).strip()
        usage = data.get("usage") or {}
        return QaReply(
            text=text,
            usage=PlanUsage(
                input_tokens=int(usage.get("total_input_tokens", 0)),
                output_tokens=int(usage.get("total_output_tokens", 0)),
                cached_tokens=int(usage.get("total_cached_tokens", 0)),
            ),
            model=data.get("model") or self._model,
            latency_ms=latency_ms,
            used_web_search=use_search,
        )

    async def async_close(self) -> None:
        return


class OpenAICompatQaProvider:
    """OpenAI-compatible Tier 2 responder (Sarvam, OpenRouter, Local, Groq, etc.)."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: aiohttp.ClientTimeout = _DEFAULT_QA_TIMEOUT,
    ) -> None:
        self._session = session
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._api_key = api_key
        self._reasoning_effort = reasoning_effort
        self._extra_headers = dict(extra_headers or {})
        self._timeout = timeout

    async def answer(
        self, system: str, user: str, *, web_search: bool = False
    ) -> QaReply:
        started = time.monotonic()
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
            "max_tokens": 180,
        }
        if self._reasoning_effort is not None:
            body["reasoning_effort"] = self._reasoning_effort
        try:
            async with self._session.post(
                self._url, json=body, headers=headers, timeout=self._timeout
            ) as resp:
                if resp.status in (401, 403):
                    raise ProviderAuthError(await resp.text())
                if resp.status != 200:
                    raise ProviderUnavailableError(
                        f"HTTP {resp.status}: {await resp.text()}"
                    )
                data = await resp.json()
        except TimeoutError as err:
            raise ProviderUnavailableError("Tier 2 request timed out") from err
        except aiohttp.ClientError as err:
            raise ProviderUnavailableError(str(err)) from err

        latency_ms = round((time.monotonic() - started) * 1000, 1)
        try:
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ProviderUnavailableError("Empty Tier 2 reply")
            usage = data.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            return QaReply(
                text=content.strip(),
                usage=PlanUsage(
                    input_tokens=int(usage.get("prompt_tokens", 0)),
                    output_tokens=int(usage.get("completion_tokens", 0)),
                    cached_tokens=int(details.get("cached_tokens", 0)),
                ),
                model=data.get("model") or self._model,
                latency_ms=latency_ms,
                used_web_search=False,
            )
        except (KeyError, IndexError, TypeError, ValueError) as err:
            raise ProviderUnavailableError(f"Malformed Tier 2 reply: {err}") from err

    async def async_close(self) -> None:
        return


class ClaudeQaProvider:
    """Anthropic Messages API Tier 2 responder."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        api_key: str,
        model: str = "claude-haiku-4-5",
        timeout: aiohttp.ClientTimeout = _DEFAULT_QA_TIMEOUT,
    ) -> None:
        self._session = session
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    async def answer(
        self, system: str, user: str, *, web_search: bool = False
    ) -> QaReply:
        started = time.monotonic()
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        }
        body: dict[str, Any] = {
            "model": self._model,
            "max_tokens": 180,
            "temperature": 0.2,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        try:
            async with self._session.post(
                MESSAGES_URL, json=body, headers=headers, timeout=self._timeout
            ) as resp:
                if resp.status in (401, 403):
                    raise ProviderAuthError(await resp.text())
                if resp.status != 200:
                    raise ProviderUnavailableError(
                        f"HTTP {resp.status}: {await resp.text()}"
                    )
                data = await resp.json()
        except TimeoutError as err:
            raise ProviderUnavailableError("Tier 2 Claude request timed out") from err
        except aiohttp.ClientError as err:
            raise ProviderUnavailableError(str(err)) from err

        latency_ms = round((time.monotonic() - started) * 1000, 1)
        texts = [
            b["text"].strip()
            for b in data.get("content", [])
            if isinstance(b, dict)
            and b.get("type") == "text"
            and isinstance(b.get("text"), str)
            and b["text"].strip()
        ]
        if not texts:
            raise ProviderUnavailableError("Empty Tier 2 Claude reply")
        usage = data.get("usage") or {}
        return QaReply(
            text=" ".join(texts),
            usage=PlanUsage(
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
                cached_tokens=int(usage.get("cache_read_input_tokens", 0)),
            ),
            model=data.get("model") or self._model,
            latency_ms=latency_ms,
            used_web_search=False,
        )

    async def async_close(self) -> None:
        return
