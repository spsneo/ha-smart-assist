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
    CONF_TIER0_ENABLED,
    CONF_TIER1_API_KEY,
    CONF_TIER1_MODEL,
    CONF_TIER1_PROVIDER,
    CONF_TIER1_THINKING,
    CONF_TIER1_TIMEOUT,
    CONF_TIER2_API_KEY,
    CONF_TIER2_MODE,
    CONF_TIER2_MODEL,
    CONF_TIER2_PROVIDER,
    CONF_TIER2_WEB_SEARCH,
    DOMAIN,
    PROVIDER_GEMINI,
    PROVIDER_SARVAM,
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

    # Disable Tier 2 -> creates entry
    with patch("custom_components.smart_assist.async_setup_entry", return_value=True):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_TIER2_MODE: TIER2_DISABLED}
        )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_TIER1_PROVIDER] == PROVIDER_SARVAM
    assert result["data"][CONF_TIER1_MODEL] == "deepseekv4.1-flash-1214"
    assert result["data"][CONF_TIER2_MODE] == TIER2_DISABLED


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

    with (
        patch(
            "custom_components.smart_assist.config_flow.async_validate_qa",
            new=AsyncMock(),
        ),
        patch("custom_components.smart_assist.async_setup_entry", return_value=True),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER2_API_KEY: "gemini-key",
                CONF_TIER2_MODEL: "gemini-3.5-flash-lite",
            },
        )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_TIER2_PROVIDER] == PROVIDER_GEMINI
    assert result["data"][CONF_TIER2_MODEL] == "gemini-3.5-flash-lite"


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

    # 2. Reconfigure flow switches Tier 1 provider to Gemini & disables Tier 2
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": SOURCE_RECONFIGURE, "entry_id": entry.entry_id},
    )
    assert result["step_id"] == "user"
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TIER1_PROVIDER: PROVIDER_GEMINI}
    )
    with patch(
        "custom_components.smart_assist.config_flow.async_validate_planner",
        new=AsyncMock(),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_TIER1_API_KEY: "gem-primary",
                CONF_TIER1_MODEL: "gemini-3.5-flash-lite",
            },
        )
    with patch("custom_components.smart_assist.async_setup_entry", return_value=True):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_TIER2_MODE: TIER2_DISABLED}
        )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert entry.data[CONF_TIER1_PROVIDER] == PROVIDER_GEMINI
    assert CONF_TIER2_API_KEY not in entry.data
    assert CONF_TIER1_MODEL not in entry.options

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
