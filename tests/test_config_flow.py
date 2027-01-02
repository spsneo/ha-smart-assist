"""Tests for Smart Assist ConfigFlow, Reconfigure, Reauth, and OptionsFlow."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from homeassistant.config_entries import SOURCE_REAUTH, SOURCE_RECONFIGURE, SOURCE_USER
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant.common import MockConfigEntry

from custom_components.smart_assist.const import (
    CONF_ALLOW_WHOLE_HOME,
    CONF_DAILY_TOKEN_BUDGET,
    CONF_PHRASE_CACHE_ENABLED,
    CONF_SCHEDULES_ENABLED,
    CONF_STT_API_KEY,
    CONF_STT_MODEL,
    CONF_STT_PROVIDER,
    CONF_STT_VOCAB_ENABLED,
    CONF_TIER0_ENABLED,
    CONF_TIER1_API_KEY,
    CONF_TIER1_BASE_URL,
    CONF_TIER1_MODEL,
    CONF_TIER1_PROVIDER,
    CONF_TIER1_THINKING,
    CONF_TIER1_TIMEOUT,
    CONF_TIER2_API_KEY,
    CONF_TIER2_BASE_URL,
    CONF_TIER2_MODE,
    CONF_TIER2_MODEL,
    CONF_TIER2_PROVIDER,
    CONF_TIER2_WEB_SEARCH,
    DEFAULT_GEMINI_STT_MODEL,
    DEFAULT_SARVAM_STT_MODEL,
    DOMAIN,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI_COMPAT,
    PROVIDER_OPENROUTER,
    PROVIDER_SARVAM,
    STT_DISABLED,
    STT_PROVIDER_GEMINI,
    STT_PROVIDER_SARVAM,
    THINKING_OFF,
    TIER2_DISABLED,
    TIER2_SEPARATE,
)
from custom_components.smart_assist.providers import (
    ProviderAuthError,
    ProviderUnavailableError,
)


async def test_config_flow_tier1_only_and_validation_errors(
    ha_ready: HomeAssistant,
) -> None:
    hass = ha_ready
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"

    # Pick Sarvam for Tier 1
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER1_PROVIDER: PROVIDER_SARVAM}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "tier1_settings"

    # Bad key -> invalid_auth
    with patch(
        "custom_components.smart_assist.config_flow.async_validate_planner",
        side_effect=ProviderAuthError("401"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER1_API_KEY: "bad-key",
                CONF_TIER1_MODEL: "deepseekv4.1-flash-1214",
            },
        )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "invalid_auth"}

    # Network error -> cannot_connect
    with patch(
        "custom_components.smart_assist.config_flow.async_validate_planner",
        side_effect=ProviderUnavailableError("down"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER1_API_KEY: "good-key",
                CONF_TIER1_MODEL: "deepseekv4.1-flash-1214",
            },
        )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "cannot_connect"}

    # Valid key -> advances to tier2_mode
    with patch(
        "custom_components.smart_assist.config_flow.async_validate_planner",
        new=AsyncMock(),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER1_API_KEY: "good-key",
                CONF_TIER1_MODEL: "deepseekv4.1-flash-1214",
            },
        )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "tier2_mode"

    # Disable Tier 2 -> advances to single-form stt step
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER2_MODE: TIER2_DISABLED}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "stt"

    # Disable STT -> creates entry
    with patch("custom_components.smart_assist.async_setup_entry", return_value=True):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_STT_PROVIDER: STT_DISABLED}
        )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_TIER1_PROVIDER] == PROVIDER_SARVAM
    assert result["data"][CONF_TIER1_MODEL] == "deepseekv4.1-flash-1214"
    assert result["data"][CONF_TIER2_MODE] == TIER2_DISABLED
    assert result["data"][CONF_STT_PROVIDER] == STT_DISABLED


async def test_config_flow_separate_tier2_gemini(
    ha_ready: HomeAssistant,
) -> None:
    hass = ha_ready
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER1_PROVIDER: PROVIDER_SARVAM}
    )
    with patch(
        "custom_components.smart_assist.config_flow.async_validate_planner",
        new=AsyncMock(),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER1_API_KEY: "sarvam-key",
                CONF_TIER1_MODEL: "deepseekv4.1-flash-1214",
            },
        )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER2_MODE: TIER2_SEPARATE}
    )
    assert result["step_id"] == "tier2_provider"

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER2_PROVIDER: PROVIDER_GEMINI}
    )
    assert result["step_id"] == "tier2_settings"

    with patch(
        "custom_components.smart_assist.config_flow.async_validate_qa",
        new=AsyncMock(),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER2_API_KEY: "gemini-key",
                CONF_TIER2_MODEL: "gemini-3.5-flash-lite",
            },
        )
    assert result["step_id"] == "stt"

    with patch("custom_components.smart_assist.async_setup_entry", return_value=True):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_STT_PROVIDER: STT_DISABLED}
        )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_TIER2_PROVIDER] == PROVIDER_GEMINI
    assert result["data"][CONF_TIER2_MODEL] == "gemini-3.5-flash-lite"
    assert result["data"][CONF_STT_PROVIDER] == STT_DISABLED


async def test_reauth_reconfigure_and_options_flows(
    ha_ready: HomeAssistant,
) -> None:
    hass = ha_ready
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Smart Assist (deepseekv4.1-flash-1214)",
        data={
            CONF_TIER1_PROVIDER: PROVIDER_SARVAM,
            CONF_TIER1_API_KEY: "old-key",
            CONF_TIER1_MODEL: "deepseekv4.1-flash-1214",
            CONF_TIER2_MODE: TIER2_SEPARATE,
            CONF_TIER2_PROVIDER: PROVIDER_GEMINI,
            CONF_TIER2_API_KEY: "gem-key",
            CONF_TIER2_MODEL: "gemini-3.5-flash-lite",
        },
        options={CONF_TIER1_MODEL: "deepseekv4.1-flash-1214"},
    )
    entry.add_to_hass(hass)

    # 1. Reauth flow updates Tier 1 key
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": SOURCE_REAUTH, "entry_id": entry.entry_id},
        data=entry.data,
    )
    assert result["step_id"] == "reauth_confirm"
    with (
        patch(
            "custom_components.smart_assist.config_flow.async_validate_planner",
            new=AsyncMock(),
        ),
        patch("custom_components.smart_assist.async_setup_entry", return_value=True),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_TIER1_API_KEY: "fresh-key"}
        )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert entry.data[CONF_TIER1_API_KEY] == "fresh-key"

    # 2. Reconfigure menu -> Tier 1 only (finishes directly without Tier 2 / STT)
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": SOURCE_RECONFIGURE, "entry_id": entry.entry_id},
    )
    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "reconfigure"
    assert result["menu_options"] == ["user", "tier2_mode", "stt"]

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"next_step_id": "user"}
    )
    assert result["step_id"] == "user"
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER1_PROVIDER: PROVIDER_GEMINI}
    )
    with (
        patch(
            "custom_components.smart_assist.config_flow.async_validate_planner",
            new=AsyncMock(),
        ),
        patch("custom_components.smart_assist.async_setup_entry", return_value=True),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER1_API_KEY: "gem-primary",
                CONF_TIER1_MODEL: "gemini-3.5-flash-lite",
            },
        )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert entry.data[CONF_TIER1_PROVIDER] == PROVIDER_GEMINI
    assert CONF_TIER1_MODEL not in entry.options

    # 2b. Reconfigure menu -> Tier 2 only (disables Tier 2 directly)
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": SOURCE_RECONFIGURE, "entry_id": entry.entry_id},
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"next_step_id": "tier2_mode"}
    )
    assert result["step_id"] == "tier2_mode"
    with patch("custom_components.smart_assist.async_setup_entry", return_value=True):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_TIER2_MODE: TIER2_DISABLED}
        )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert CONF_TIER2_API_KEY not in entry.data

    # 3. OptionsFlow saves runtime tuning options
    opt_res = await hass.config_entries.options.async_init(entry.entry_id)
    assert opt_res["type"] is FlowResultType.FORM
    assert opt_res["step_id"] == "init"
    opt_res = await hass.config_entries.options.async_configure(
        opt_res["flow_id"],
        {
            CONF_TIER0_ENABLED: True,
            CONF_PHRASE_CACHE_ENABLED: True,
            CONF_TIER1_MODEL: "gemini-3.6-flash",
            CONF_TIER1_THINKING: THINKING_OFF,
            CONF_TIER1_TIMEOUT: 12,
            CONF_ALLOW_WHOLE_HOME: True,
            CONF_SCHEDULES_ENABLED: True,
            CONF_DAILY_TOKEN_BUDGET: 250000,
        },
    )
    assert opt_res["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options[CONF_TIER1_MODEL] == "gemini-3.6-flash"
    assert entry.options[CONF_DAILY_TOKEN_BUDGET] == 250000
    assert CONF_TIER2_WEB_SEARCH not in entry.options


async def test_reconfigure_provider_switch_and_optional_key_clearing(
    ha_ready: HomeAssistant,
) -> None:
    """Switching providers drops old credentials; clearing optional key clears it."""
    import probatio as vol

    hass = ha_ready
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Smart Assist (deepseek/deepseek-v4.1-flash)",
        data={
            CONF_TIER1_PROVIDER: PROVIDER_OPENROUTER,
            CONF_TIER1_API_KEY: "sk-or-secret-key",
            CONF_TIER1_BASE_URL: "https://openrouter.ai/api/v1/chat/completions",
            CONF_TIER1_MODEL: "deepseek/deepseek-v4.1-flash",
            CONF_TIER2_MODE: TIER2_SEPARATE,
            CONF_TIER2_PROVIDER: PROVIDER_GEMINI,
            CONF_TIER2_API_KEY: "gemini-secret-key",
            CONF_TIER2_BASE_URL: "https://generativelanguage.googleapis.com",
            CONF_TIER2_MODEL: "gemini-3.5-flash-lite",
        },
    )
    entry.add_to_hass(hass)

    # 1. Reconfigure Tier 1 via menu: OpenRouter -> Custom OpenAI-compatible.
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": SOURCE_RECONFIGURE, "entry_id": entry.entry_id},
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"next_step_id": "user"}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER1_PROVIDER: PROVIDER_OPENAI_COMPAT}
    )
    assert result["step_id"] == "tier1_settings"
    schema_keys = {k.schema: k for k in result["data_schema"].schema}
    # Old OpenRouter key, base URL, and model must NOT be carried over.
    t1_key_marker = schema_keys[CONF_TIER1_API_KEY]
    assert t1_key_marker.default is vol.UNDEFINED
    assert t1_key_marker.description is None
    assert (
        schema_keys[CONF_TIER1_BASE_URL].default()
        != "https://openrouter.ai/api/v1/chat/completions"
    )
    assert schema_keys[CONF_TIER1_MODEL].default() != "deepseek/deepseek-v4.1-flash"

    # Submitting with optional key omitted must send api_key=None and save "".
    validate_t1 = AsyncMock()
    with (
        patch(
            "custom_components.smart_assist.config_flow.async_validate_planner",
            new=validate_t1,
        ),
        patch("custom_components.smart_assist.async_setup_entry", return_value=True),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER1_BASE_URL: "http://192.168.1.50:11434/v1/chat/completions",
                CONF_TIER1_MODEL: "gemma4:e4b",
            },
        )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert validate_t1.await_args is not None
    assert validate_t1.await_args.kwargs["api_key"] is None
    assert entry.data[CONF_TIER1_API_KEY] == ""

    # 1b. Reconfigure Tier 2 via menu: Gemini -> Custom OpenAI-compatible.
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": SOURCE_RECONFIGURE, "entry_id": entry.entry_id},
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"next_step_id": "tier2_mode"}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER2_MODE: TIER2_SEPARATE}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER2_PROVIDER: PROVIDER_OPENAI_COMPAT}
    )
    assert result["step_id"] == "tier2_settings"
    t2_keys = {k.schema: k for k in result["data_schema"].schema}
    assert t2_keys[CONF_TIER2_API_KEY].default is vol.UNDEFINED
    assert t2_keys[CONF_TIER2_API_KEY].description is None
    assert t2_keys[CONF_TIER2_MODEL].default() != "gemini-3.5-flash-lite"

    validate_t2 = AsyncMock()
    with (
        patch(
            "custom_components.smart_assist.config_flow.async_validate_qa",
            new=validate_t2,
        ),
        patch("custom_components.smart_assist.async_setup_entry", return_value=True),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER2_BASE_URL: "http://192.168.1.50:11434/v1/chat/completions",
                CONF_TIER2_MODEL: "gemma4:e4b",
            },
        )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert validate_t2.await_args is not None
    assert validate_t2.await_args.kwargs["api_key"] is None
    assert entry.data[CONF_TIER2_API_KEY] == ""

    # 2. Same provider (Custom -> Custom) with a stored key: changing only base_url
    #    and clearing the optional key must NOT re-inject the old key via default=.
    hass.config_entries.async_update_entry(
        entry,
        data={
            **entry.data,
            CONF_TIER1_API_KEY: "custom-bearer-token",
            CONF_TIER1_BASE_URL: "https://api.example.com/v1/chat/completions",
        },
    )
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": SOURCE_RECONFIGURE, "entry_id": entry.entry_id},
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"next_step_id": "user"}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER1_PROVIDER: PROVIDER_OPENAI_COMPAT}
    )
    assert result["step_id"] == "tier1_settings"
    same_keys = {k.schema: k for k in result["data_schema"].schema}
    assert same_keys[CONF_TIER1_API_KEY].default is vol.UNDEFINED
    assert same_keys[CONF_TIER1_API_KEY].description == {
        "suggested_value": "custom-bearer-token"
    }

    validate_same = AsyncMock()
    with (
        patch(
            "custom_components.smart_assist.config_flow.async_validate_planner",
            new=validate_same,
        ),
        patch("custom_components.smart_assist.async_setup_entry", return_value=True),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER1_BASE_URL: "http://192.168.1.99:11434/v1/chat/completions",
                CONF_TIER1_MODEL: "gemma4:e4b",
            },
        )
    assert result["reason"] == "reconfigure_successful"
    assert validate_same.await_args is not None
    assert validate_same.await_args.kwargs["api_key"] is None
    assert entry.data[CONF_TIER1_API_KEY] == ""


async def test_config_flow_gemini_stt_separate_key_and_validation(
    ha_ready: HomeAssistant,
) -> None:
    """STT step requires a Gemini key when neither Tier 1 nor Tier 2 uses Gemini."""
    hass = ha_ready
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER1_PROVIDER: PROVIDER_OPENROUTER}
    )
    with patch(
        "custom_components.smart_assist.config_flow.async_validate_planner",
        new=AsyncMock(),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER1_API_KEY: "or-key",
                CONF_TIER1_MODEL: "deepseek/deepseek-v4.1-flash-1214",
            },
        )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER2_MODE: TIER2_DISABLED}
    )
    assert result["step_id"] == "stt"

    # Missing key when neither Tier 1 nor Tier 2 is Gemini -> invalid_auth
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_STT_PROVIDER: STT_PROVIDER_GEMINI}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "invalid_auth"}

    # Auth failure -> invalid_auth
    with patch(
        "custom_components.smart_assist.config_flow.async_validate_stt",
        side_effect=ProviderAuthError("invalid key"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_STT_PROVIDER: STT_PROVIDER_GEMINI,
                CONF_STT_API_KEY: "bad-gem",
            },
        )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "invalid_auth"}

    # Network failure -> cannot_connect
    with patch(
        "custom_components.smart_assist.config_flow.async_validate_stt",
        side_effect=ProviderUnavailableError("timeout"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_STT_PROVIDER: STT_PROVIDER_GEMINI,
                CONF_STT_API_KEY: "good-gem",
            },
        )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "cannot_connect"}

    # Valid key with blank model -> defaults to gemini-transcribe-live-1
    validate_stt = AsyncMock()
    with (
        patch(
            "custom_components.smart_assist.config_flow.async_validate_stt",
            new=validate_stt,
        ),
        patch("custom_components.smart_assist.async_setup_entry", return_value=True),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_STT_PROVIDER: STT_PROVIDER_GEMINI,
                CONF_STT_API_KEY: "good-gem",
            },
        )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert validate_stt.await_args is not None
    assert validate_stt.await_args.kwargs["api_key"] == "good-gem"
    assert validate_stt.await_args.kwargs["model"] == DEFAULT_GEMINI_STT_MODEL
    assert result["data"][CONF_STT_PROVIDER] == STT_PROVIDER_GEMINI
    assert result["data"][CONF_STT_API_KEY] == "good-gem"
    assert result["data"][CONF_STT_MODEL] == DEFAULT_GEMINI_STT_MODEL


async def test_reconfigure_stt_direct_menu_and_provider_switch_to_sarvam(
    ha_ready: HomeAssistant,
) -> None:
    """Reconfigure menu jumps straight to STT and safely switches Gemini -> Sarvam."""
    hass = ha_ready
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Smart Assist (deepseekv4.1-flash-1214)",
        data={
            CONF_TIER1_PROVIDER: PROVIDER_SARVAM,
            CONF_TIER1_API_KEY: "sarvam-tier1-key",
            CONF_TIER1_MODEL: "deepseekv4.1-flash-1214",
            CONF_TIER2_MODE: TIER2_DISABLED,
            CONF_STT_PROVIDER: STT_PROVIDER_GEMINI,
            CONF_STT_API_KEY: "old-gemini-stt-key",
            CONF_STT_MODEL: DEFAULT_GEMINI_STT_MODEL,
        },
        options={
            CONF_TIER1_MODEL: "deepseekv4.1-flash-1214",
            CONF_STT_MODEL: DEFAULT_GEMINI_STT_MODEL,
        },
    )
    entry.add_to_hass(hass)

    # Jump straight to STT via Reconfigure menu
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": SOURCE_RECONFIGURE, "entry_id": entry.entry_id},
    )
    assert result["type"] is FlowResultType.MENU
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"next_step_id": "stt"}
    )
    assert result["step_id"] == "stt"

    # Switch Gemini -> Sarvam even if old suggested Gemini key/model stayed in form:
    # must drop old Gemini key/model, reuse Tier 1 Sarvam key, and default to saaras:v4.
    validate_stt = AsyncMock()
    with (
        patch(
            "custom_components.smart_assist.config_flow.async_validate_stt",
            new=validate_stt,
        ),
        patch("custom_components.smart_assist.async_setup_entry", return_value=True),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_STT_PROVIDER: STT_PROVIDER_SARVAM,
                CONF_STT_API_KEY: "old-gemini-stt-key",
                CONF_STT_MODEL: DEFAULT_GEMINI_STT_MODEL,
            },
        )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert validate_stt.await_args is not None
    assert validate_stt.await_args.kwargs["provider_key"] == STT_PROVIDER_SARVAM
    assert validate_stt.await_args.kwargs["api_key"] == "sarvam-tier1-key"
    assert validate_stt.await_args.kwargs["model"] == DEFAULT_SARVAM_STT_MODEL
    assert entry.data[CONF_STT_PROVIDER] == STT_PROVIDER_SARVAM
    assert entry.data[CONF_STT_API_KEY] == ""
    assert entry.data[CONF_STT_MODEL] == DEFAULT_SARVAM_STT_MODEL
    # Tier 1 option preserved; stale STT option cleared
    assert entry.options[CONF_TIER1_MODEL] == "deepseekv4.1-flash-1214"
    assert CONF_STT_MODEL not in entry.options


async def test_config_flow_gemini_stt_reuses_tier2_gemini_key(
    ha_ready: HomeAssistant,
) -> None:
    """Leaving STT API key blank reuses a configured Tier 2 Gemini key."""
    hass = ha_ready
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER1_PROVIDER: PROVIDER_SARVAM}
    )
    with patch(
        "custom_components.smart_assist.config_flow.async_validate_planner",
        new=AsyncMock(),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER1_API_KEY: "sarvam-key",
                CONF_TIER1_MODEL: "deepseekv4.1-flash-1214",
            },
        )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER2_MODE: TIER2_SEPARATE}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER2_PROVIDER: PROVIDER_GEMINI}
    )
    with patch(
        "custom_components.smart_assist.config_flow.async_validate_qa",
        new=AsyncMock(),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER2_API_KEY: "shared-gem-key",
                CONF_TIER2_MODEL: "gemini-3.5-flash-lite",
            },
        )
    assert result["step_id"] == "stt"

    validate_stt = AsyncMock()
    with (
        patch(
            "custom_components.smart_assist.config_flow.async_validate_stt",
            new=validate_stt,
        ),
        patch("custom_components.smart_assist.async_setup_entry", return_value=True),
    ):
        # Omit CONF_STT_API_KEY -> validates using Tier 2 Gemini key & stores ""
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_STT_PROVIDER: STT_PROVIDER_GEMINI,
                CONF_STT_MODEL: DEFAULT_GEMINI_STT_MODEL,
            },
        )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert validate_stt.await_args is not None
    assert validate_stt.await_args.kwargs["api_key"] == "shared-gem-key"
    assert result["data"][CONF_STT_PROVIDER] == STT_PROVIDER_GEMINI
    assert result["data"][CONF_STT_API_KEY] == ""
    assert result["data"][CONF_STT_MODEL] == DEFAULT_GEMINI_STT_MODEL

    # OptionsFlow exposes stt_model and stt_vocab_enabled when STT is enabled
    entry = result["result"]
    assert entry is not None
    opt_res = await hass.config_entries.options.async_init(entry.entry_id)
    opt_keys = {k.schema for k in opt_res["data_schema"].schema}
    assert CONF_STT_MODEL in opt_keys
    assert CONF_STT_VOCAB_ENABLED in opt_keys
