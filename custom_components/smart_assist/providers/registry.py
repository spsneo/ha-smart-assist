"""Pluggable provider registry for Smart Assist Tier 1 and Tier 2.

Adding a new inference provider is one ProviderSpec entry here (or zero code if
it speaks OpenAI-compatible HTTP — users pick `openai_compat` in the HA UI).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import aiohttp

from ..const import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_LOCAL_URL,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_OPENROUTER_URL,
    DEFAULT_SARVAM_MODEL,
    DEFAULT_SARVAM_URL,
    DEFAULT_TIER1_TIMEOUT,
    DEFAULT_TIER2_TIMEOUT,
    PROVIDER_CLAUDE,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI_COMPAT,
    PROVIDER_OPENROUTER,
    PROVIDER_SARVAM,
    THINKING_AUTO,
    THINKING_LOW,
    THINKING_MINIMAL,
    THINKING_OFF,
)
from .base import PlannerProvider
from .claude import ClaudePlanner
from .gemini import GeminiPlanner
from .openai_compat import OpenAICompatPlanner
from .qa import ClaudeQaProvider, GeminiQaProvider, OpenAICompatQaProvider, QaProvider

type ProtocolKind = Literal["openai_compat", "gemini", "claude"]


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    key: str
    protocol: ProtocolKind
    default_model: str
    suggested_models: tuple[str, ...]
    default_base_url: str | None = None
    key_required: bool = True
    url_editable: bool = False
    supports_web_search: bool = False
    supports_session_affinity: bool = False


PROVIDER_REGISTRY: dict[str, ProviderSpec] = {
    PROVIDER_SARVAM: ProviderSpec(
        key=PROVIDER_SARVAM,
        protocol="openai_compat",
        default_base_url=DEFAULT_SARVAM_URL,
        default_model=DEFAULT_SARVAM_MODEL,
        suggested_models=(
            "deepseekv4.1-flash-1214",
            "gemma4",
            "sarvam-105b-conversations",
            "glm5.3-flash",
            "sarvam-105b",
        ),
        key_required=True,
        supports_session_affinity=True,
    ),
    PROVIDER_GEMINI: ProviderSpec(
        key=PROVIDER_GEMINI,
        protocol="gemini",
        default_model=DEFAULT_GEMINI_MODEL,
        suggested_models=(
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.8-flash",
            "gemma-4-26b-a4b-it",
            "gemma-4-31b-it",
        ),
        key_required=True,
        supports_web_search=True,
    ),
    PROVIDER_OPENROUTER: ProviderSpec(
        key=PROVIDER_OPENROUTER,
        protocol="openai_compat",
        default_base_url=DEFAULT_OPENROUTER_URL,
        default_model=DEFAULT_OPENROUTER_MODEL,
        suggested_models=(
            "deepseek/deepseek-v4.1-flash-1214",
            "google/gemma-4-26b-a4b-it",
            "google/gemma-4-31b-it",
        ),
        key_required=True,
    ),
    PROVIDER_CLAUDE: ProviderSpec(
        key=PROVIDER_CLAUDE,
        protocol="claude",
        default_model=DEFAULT_CLAUDE_MODEL,
        suggested_models=(
            "claude-haiku-4-5",
            "claude-sonnet-4-5",
        ),
        key_required=True,
    ),
    PROVIDER_OPENAI_COMPAT: ProviderSpec(
        key=PROVIDER_OPENAI_COMPAT,
        protocol="openai_compat",
        default_base_url=DEFAULT_LOCAL_URL,
        default_model=DEFAULT_LOCAL_MODEL,
        suggested_models=(
            "gemma4:e4b",
            "gemma4:e2b",
            "qwen3:4b",
        ),
        key_required=False,
        url_editable=True,
    ),
}


def resolve_reasoning_effort(provider_key: str, model: str, thinking: str) -> str | None:
    """Resolve OpenAI-compatible `reasoning_effort` for a provider + model."""
    if thinking == THINKING_OFF:
        return "none"
    if thinking == THINKING_LOW:
        return "low"
    if thinking == THINKING_MINIMAL:
        return "none"
    # THINKING_AUTO: disable reasoning on models where it is on by default.
    if provider_key == PROVIDER_SARVAM:
        if model == "sarvam-105b" or model.startswith("deepseekv4.1-flash"):
            return "none"
        return None
    if provider_key == PROVIDER_OPENROUTER:
        return "none"
    return None


def resolve_gemini_thinking(model: str, thinking: str) -> str | None:
    """Resolve Gemini Interactions API `thinking_level` for a model."""
    if model.startswith("gemma-"):
        return None
    if thinking == THINKING_LOW:
        return "low"
    if thinking in (THINKING_AUTO, THINKING_OFF, THINKING_MINIMAL):
        return "low" if model == "gemini-3.8-flash" else "minimal"
    return "minimal"


def build_planner(
    session: aiohttp.ClientSession,
    *,
    provider_key: str,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    thinking: str = THINKING_AUTO,
    timeout_s: float = DEFAULT_TIER1_TIMEOUT,
    affinity_id: str | None = None,
) -> PlannerProvider:
    """Instantiate a Tier 1 PlannerProvider from config settings."""
    spec = PROVIDER_REGISTRY[provider_key]
    chosen_model = (model or "").strip() or spec.default_model
    timeout = aiohttp.ClientTimeout(total=max(1.0, float(timeout_s)))

    if spec.protocol == "gemini":
        return GeminiPlanner(
            session,
            api_key=api_key or "",
            model=chosen_model,
            thinking_level=resolve_gemini_thinking(chosen_model, thinking),
            timeout=timeout,
        )

    if spec.protocol == "claude":
        return ClaudePlanner(
            session,
            api_key=api_key or "",
            model=chosen_model,
            timeout=timeout,
        )

    url = (base_url or "").strip() or spec.default_base_url or DEFAULT_LOCAL_URL
    headers = (
        {"x-session-affinity": affinity_id}
        if spec.supports_session_affinity and affinity_id
        else None
    )
    return OpenAICompatPlanner(
        session,
        base_url=url,
        model=chosen_model,
        api_key=api_key or None,
        timeout=timeout,
        reasoning_effort=resolve_reasoning_effort(provider_key, chosen_model, thinking),
        extra_headers=headers,
    )


def build_qa_provider(
    session: aiohttp.ClientSession,
    *,
    provider_key: str,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    allow_web_search: bool = True,
    timeout_s: float = DEFAULT_TIER2_TIMEOUT,
) -> QaProvider:
    """Instantiate a Tier 2 QaProvider from config settings."""
    spec = PROVIDER_REGISTRY[provider_key]
    chosen_model = (model or "").strip() or spec.default_model
    timeout = aiohttp.ClientTimeout(total=max(1.0, float(timeout_s)))

    if spec.protocol == "gemini":
        return GeminiQaProvider(
            session,
            api_key=api_key or "",
            model=chosen_model,
            thinking_level=resolve_gemini_thinking(chosen_model, THINKING_MINIMAL),
            allow_web_search=allow_web_search,
            timeout=timeout,
        )

    if spec.protocol == "claude":
        return ClaudeQaProvider(
            session,
            api_key=api_key or "",
            model=chosen_model,
            timeout=timeout,
        )

    url = (base_url or "").strip() or spec.default_base_url or DEFAULT_LOCAL_URL
    return OpenAICompatQaProvider(
        session,
        base_url=url,
        model=chosen_model,
        api_key=api_key or None,
        reasoning_effort=resolve_reasoning_effort(
            provider_key, chosen_model, THINKING_AUTO
        ),
        timeout=timeout,
    )


async def async_validate_planner(
    session: aiohttp.ClientSession,
    *,
    provider_key: str,
    api_key: str | None,
    base_url: str | None,
    model: str | None,
) -> None:
    """Send one tiny probe request so bad credentials or URLs fail during setup."""
    planner = build_planner(
        session,
        provider_key=provider_key,
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout_s=8.0,
    )
    try:
        await planner.plan(
            'Output JSON: {"lane":"decline","reply":"ok"}',
            '{"utterance":"ping"}',
        )
    finally:
        await planner.async_close()


async def async_validate_qa(
    session: aiohttp.ClientSession,
    *,
    provider_key: str,
    api_key: str | None,
    base_url: str | None,
    model: str | None,
) -> None:
    """Send one tiny Tier 2 probe request to verify credentials/model during setup."""
    qa = build_qa_provider(
        session,
        provider_key=provider_key,
        model=model,
        api_key=api_key,
        base_url=base_url,
        allow_web_search=False,
        timeout_s=8.0,
    )
    try:
        await qa.answer("Reply with ok.", "ping", web_search=False)
    finally:
        await qa.async_close()
