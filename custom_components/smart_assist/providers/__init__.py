"""Pluggable HTTP planner and Tier 2 Q&A providers for Smart Assist."""

from .base import (
    PlannerProvider,
    ProviderAuthError,
    ProviderError,
    ProviderUnavailableError,
)
from .claude import ClaudePlanner
from .gemini import GeminiPlanner
from .openai_compat import OpenAICompatPlanner
from .prompt import system_prompt, user_prompt
from .qa import (
    ClaudeQaProvider,
    GeminiQaProvider,
    OpenAICompatQaProvider,
    QaProvider,
    QaReply,
)
from .registry import (
    PROVIDER_REGISTRY,
    ProviderSpec,
    async_validate_planner,
    async_validate_qa,
    build_planner,
    build_qa_provider,
)
from .stt import (
    GeminiLiveSttProvider,
    SarvamLiveSttProvider,
    SttProvider,
    SttStreamResult,
    async_validate_stt,
    build_stt_provider,
    default_stt_model,
)

__all__ = [
    "PROVIDER_REGISTRY",
    "ClaudePlanner",
    "ClaudeQaProvider",
    "GeminiLiveSttProvider",
    "GeminiPlanner",
    "GeminiQaProvider",
    "OpenAICompatPlanner",
    "OpenAICompatQaProvider",
    "PlannerProvider",
    "ProviderAuthError",
    "ProviderError",
    "ProviderSpec",
    "ProviderUnavailableError",
    "QaProvider",
    "QaReply",
    "SarvamLiveSttProvider",
    "SttProvider",
    "SttStreamResult",
    "async_validate_planner",
    "async_validate_qa",
    "async_validate_stt",
    "build_planner",
    "build_qa_provider",
    "build_stt_provider",
    "default_stt_model",
    "system_prompt",
    "user_prompt",
]
