"""Constants for Smart Assist."""

from __future__ import annotations

from typing import Final

DOMAIN: Final = "smart_assist"

# Provider keys
PROVIDER_SARVAM: Final = "sarvam"
PROVIDER_GEMINI: Final = "gemini"
PROVIDER_OPENROUTER: Final = "openrouter"
PROVIDER_CLAUDE: Final = "claude"
PROVIDER_OPENAI_COMPAT: Final = "openai_compat"

PROVIDERS: Final[tuple[str, ...]] = (
    PROVIDER_OPENROUTER,
    PROVIDER_GEMINI,
    PROVIDER_SARVAM,
    PROVIDER_CLAUDE,
    PROVIDER_OPENAI_COMPAT,
)

# Tier 2 modes
TIER2_DISABLED: Final = "disabled"
TIER2_SAME_AS_TIER1: Final = "same_as_tier1"
TIER2_SEPARATE: Final = "separate"

TIER2_MODES: Final[tuple[str, ...]] = (
    TIER2_DISABLED,
    TIER2_SAME_AS_TIER1,
    TIER2_SEPARATE,
)

# Speech-to-Text (STT) providers
STT_DISABLED: Final = "disabled"
STT_PROVIDER_SARVAM: Final = "sarvam"
STT_PROVIDER_GEMINI: Final = "gemini"

STT_PROVIDERS: Final[tuple[str, ...]] = (
    STT_DISABLED,
    STT_PROVIDER_SARVAM,
    STT_PROVIDER_GEMINI,
)

SARVAM_STT_MODELS: Final[tuple[str, ...]] = (
    "saaras:v4",
    "saaras:v3-realtime",
)

GEMINI_STT_MODELS: Final[tuple[str, ...]] = (
    "gemini-transcribe-live-1",
    "gemini-3.5-transcribe-live",
)

# Reasoning / thinking selector options
THINKING_AUTO: Final = "auto"
THINKING_OFF: Final = "off"
THINKING_MINIMAL: Final = "minimal"
THINKING_LOW: Final = "low"

THINKING_OPTIONS: Final[tuple[str, ...]] = (
    THINKING_AUTO,
    THINKING_OFF,
    THINKING_MINIMAL,
    THINKING_LOW,
)

# Config entry data keys (credentials & endpoints)
CONF_TIER1_PROVIDER: Final = "tier1_provider"
CONF_TIER1_API_KEY: Final = "tier1_api_key"
CONF_TIER1_BASE_URL: Final = "tier1_base_url"
CONF_TIER1_MODEL: Final = "tier1_model"

CONF_TIER2_MODE: Final = "tier2_mode"
CONF_TIER2_PROVIDER: Final = "tier2_provider"
CONF_TIER2_API_KEY: Final = "tier2_api_key"
CONF_TIER2_BASE_URL: Final = "tier2_base_url"
CONF_TIER2_MODEL: Final = "tier2_model"

CONF_STT_PROVIDER: Final = "stt_provider"
CONF_STT_API_KEY: Final = "stt_api_key"
CONF_STT_MODEL: Final = "stt_model"
CONF_STT_VOCAB_ENABLED: Final = "stt_vocab_enabled"

# Options keys (runtime tuning & safety)
CONF_TIER0_ENABLED: Final = "tier0_enabled"
CONF_PHRASE_CACHE_ENABLED: Final = "phrase_cache_enabled"
CONF_TIER1_THINKING: Final = "tier1_thinking"
CONF_TIER1_TIMEOUT: Final = "tier1_timeout"
CONF_TIER2_WEB_SEARCH: Final = "tier2_web_search"
CONF_ALLOW_WHOLE_HOME: Final = "allow_whole_home"
CONF_SCHEDULES_ENABLED: Final = "schedules_enabled"
CONF_DAILY_TOKEN_BUDGET: Final = "daily_token_budget"

# Defaults
DEFAULT_SARVAM_URL: Final = "https://api.sarvam.ai/v2"
DEFAULT_SARVAM_MODEL: Final = "deepseekv4.1-flash-1214"
DEFAULT_GEMINI_MODEL: Final = "gemini-3.5-flash-lite"
DEFAULT_OPENROUTER_URL: Final = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL: Final = "deepseek/deepseek-v4.1-flash-1214"
DEFAULT_CLAUDE_MODEL: Final = "claude-haiku-4-5"
DEFAULT_LOCAL_URL: Final = "http://localhost:11434/v1"
DEFAULT_LOCAL_MODEL: Final = "gemma4:e4b"

DEFAULT_SARVAM_STT_MODEL: Final = "saaras:v4"
DEFAULT_GEMINI_STT_MODEL: Final = "gemini-transcribe-live-1"
DEFAULT_STT_CONNECT_TIMEOUT: Final = 8.0
DEFAULT_STT_FINAL_TIMEOUT: Final = 8.0
DEFAULT_STT_MAX_DURATION: Final = 65.0
DEFAULT_TIER1_TIMEOUT: Final = 8.0
DEFAULT_TIER2_TIMEOUT: Final = 10.0
DEFAULT_SERVICE_TIMEOUT: Final = 10.0
TRACE_LENGTH: Final = 20

# Services
SERVICE_CLEAR_PHRASE_CACHE: Final = "clear_phrase_cache"
SERVICE_CANCEL_SCHEDULE: Final = "cancel_schedule"
