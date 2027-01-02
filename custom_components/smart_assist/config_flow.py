"""Config, Reconfigure, Reauth, and Options flows for Smart Assist."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import probatio as vol
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlow,
)
from homeassistant.core import callback
from homeassistant.helpers import selector
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .const import (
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
    DEFAULT_TIER1_TIMEOUT,
    DOMAIN,
    GEMINI_STT_MODELS,
    PROVIDER_GEMINI,
    PROVIDER_OPENROUTER,
    PROVIDER_SARVAM,
    PROVIDERS,
    SARVAM_STT_MODELS,
    STT_DISABLED,
    STT_PROVIDER_GEMINI,
    STT_PROVIDER_SARVAM,
    STT_PROVIDERS,
    THINKING_AUTO,
    THINKING_OPTIONS,
    TIER2_DISABLED,
    TIER2_MODES,
    TIER2_SEPARATE,
)
from .providers import (
    PROVIDER_REGISTRY,
    ProviderAuthError,
    ProviderError,
    ProviderUnavailableError,
    async_validate_planner,
    async_validate_qa,
    async_validate_stt,
    default_stt_model,
)


def _provider_selector() -> selector.SelectSelector:
    return selector.SelectSelector(
        selector.SelectSelectorConfig(
            options=list(PROVIDERS),
            mode=selector.SelectSelectorMode.DROPDOWN,
            translation_key="provider",
        )
    )


def _model_selector(provider_key: str) -> selector.SelectSelector:
    spec = PROVIDER_REGISTRY[provider_key]
    return selector.SelectSelector(
        selector.SelectSelectorConfig(
            options=list(spec.suggested_models),
            custom_value=True,
            mode=selector.SelectSelectorMode.DROPDOWN,
        )
    )


def _stt_model_selector(stt_provider: str) -> selector.SelectSelector:
    options = (
        list(SARVAM_STT_MODELS)
        if stt_provider == STT_PROVIDER_SARVAM
        else list(GEMINI_STT_MODELS)
    )
    return selector.SelectSelector(
        selector.SelectSelectorConfig(
            options=options,
            custom_value=True,
            mode=selector.SelectSelectorMode.DROPDOWN,
        )
    )


def _inherited_stt_key(data: Mapping[str, Any], stt_provider: str) -> str:
    """Return an already-configured Tier 1/2 key matching the STT provider, if any."""
    matching_llm: str | None = None
    if stt_provider == STT_PROVIDER_SARVAM:
        matching_llm = PROVIDER_SARVAM
    elif stt_provider == STT_PROVIDER_GEMINI:
        matching_llm = PROVIDER_GEMINI
    if matching_llm is None:
        return ""
    if data.get(CONF_TIER1_PROVIDER) == matching_llm:
        key = str(data.get(CONF_TIER1_API_KEY) or "").strip()
        if key:
            return key
    if (
        data.get(CONF_TIER2_MODE) == TIER2_SEPARATE
        and data.get(CONF_TIER2_PROVIDER) == matching_llm
    ):
        key = str(data.get(CONF_TIER2_API_KEY) or "").strip()
        if key:
            return key
    return ""


def _settings_schema(
    provider_key: str,
    *,
    key_field: str,
    url_field: str,
    model_field: str,
    defaults: Mapping[str, Any] | None = None,
) -> vol.Schema:
    spec = PROVIDER_REGISTRY[provider_key]
    d = defaults or {}
    fields: dict[Any, Any] = {}

    default_key = str(d.get(key_field) or "")
    key_desc = {"suggested_value": default_key} if default_key else None
    if spec.key_required:
        key_marker: Any = (
            vol.Required(key_field, description=key_desc)
            if key_desc
            else vol.Required(key_field)
        )
    else:
        key_marker = (
            vol.Optional(key_field, description=key_desc)
            if key_desc
            else vol.Optional(key_field)
        )
    fields[key_marker] = selector.TextSelector(
        selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
    )

    if spec.url_editable:
        default_url = str(d.get(url_field) or spec.default_base_url or "")
        fields[vol.Required(url_field, default=default_url)] = selector.TextSelector(
            selector.TextSelectorConfig(type=selector.TextSelectorType.URL)
        )

    default_model = str(d.get(model_field) or spec.default_model)
    fields[vol.Required(model_field, default=default_model)] = _model_selector(
        provider_key
    )
    return vol.Schema(fields)


def _entry_title(data: Mapping[str, Any]) -> str:
    provider = data.get(CONF_TIER1_PROVIDER, PROVIDER_OPENROUTER)
    model = data.get(CONF_TIER1_MODEL) or PROVIDER_REGISTRY[provider].default_model
    return f"Smart Assist ({model})"


class SmartAssistConfigFlow(ConfigFlow, domain=DOMAIN):
    """Multi-step pluggable setup, reconfigure, and reauth flow for Smart Assist."""

    VERSION = 1

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}
        self._reconfiguring: bool = False
        self._reconfigure_section: str | None = None

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        return SmartAssistOptionsFlow(config_entry)

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Step 1: pick the Tier 1 planner provider."""
        if self._reconfiguring:
            self._reconfigure_section = "tier1"
        if user_input is not None:
            new_provider = user_input[CONF_TIER1_PROVIDER]
            if self._data.get(CONF_TIER1_PROVIDER) != new_provider:
                self._data.pop(CONF_TIER1_API_KEY, None)
                self._data.pop(CONF_TIER1_BASE_URL, None)
                self._data.pop(CONF_TIER1_MODEL, None)
            self._data[CONF_TIER1_PROVIDER] = new_provider
            return await self.async_step_tier1_settings()

        default_provider = self._data.get(CONF_TIER1_PROVIDER, PROVIDER_OPENROUTER)
        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        CONF_TIER1_PROVIDER, default=default_provider
                    ): _provider_selector()
                }
            ),
        )

    async def async_step_tier1_settings(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Step 2: configure & live-validate Tier 1 credentials and model."""
        provider_key = str(self._data.get(CONF_TIER1_PROVIDER, PROVIDER_OPENROUTER))
        spec = PROVIDER_REGISTRY[provider_key]
        errors: dict[str, str] = {}

        if user_input is not None:
            api_key = str(user_input.get(CONF_TIER1_API_KEY) or "").strip()
            base_url = (
                str(user_input.get(CONF_TIER1_BASE_URL) or "").strip()
                if spec.url_editable
                else (spec.default_base_url or "")
            )
            model = str(user_input.get(CONF_TIER1_MODEL) or spec.default_model).strip()

            try:
                await async_validate_planner(
                    async_get_clientsession(self.hass),
                    provider_key=provider_key,
                    api_key=api_key or None,
                    base_url=base_url or None,
                    model=model,
                )
            except ProviderAuthError:
                errors["base"] = "invalid_auth"
            except ProviderUnavailableError:
                errors["base"] = "cannot_connect"
            except ProviderError:
                errors["base"] = "unknown"
            else:
                self._data[CONF_TIER1_API_KEY] = api_key
                self._data[CONF_TIER1_BASE_URL] = base_url
                self._data[CONF_TIER1_MODEL] = model
                if self._reconfiguring:
                    return self._finish_flow()
                return await self.async_step_tier2_mode()

        defaults = user_input if user_input is not None else self._data
        return self.async_show_form(
            step_id="tier1_settings",
            data_schema=_settings_schema(
                provider_key,
                key_field=CONF_TIER1_API_KEY,
                url_field=CONF_TIER1_BASE_URL,
                model_field=CONF_TIER1_MODEL,
                defaults=defaults,
            ),
            errors=errors,
        )

    async def async_step_tier2_mode(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Step 3: choose Tier 2 mode (disabled, same as Tier 1, or separate)."""
        if self._reconfiguring:
            self._reconfigure_section = "tier2"
        if user_input is not None:
            mode = user_input[CONF_TIER2_MODE]
            self._data[CONF_TIER2_MODE] = mode
            if mode == TIER2_SEPARATE:
                return await self.async_step_tier2_provider()
            self._data.pop(CONF_TIER2_PROVIDER, None)
            self._data.pop(CONF_TIER2_API_KEY, None)
            self._data.pop(CONF_TIER2_BASE_URL, None)
            self._data.pop(CONF_TIER2_MODEL, None)
            if self._reconfiguring:
                return self._finish_flow()
            return await self.async_step_stt()

        default_mode = self._data.get(CONF_TIER2_MODE, TIER2_DISABLED)
        return self.async_show_form(
            step_id="tier2_mode",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        CONF_TIER2_MODE, default=default_mode
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=list(TIER2_MODES),
                            mode=selector.SelectSelectorMode.DROPDOWN,
                            translation_key="tier2_mode",
                        )
                    )
                }
            ),
        )

    async def async_step_tier2_provider(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Step 4 (optional): pick a separate Tier 2 Q&A / web-search provider."""
        if user_input is not None:
            new_provider = user_input[CONF_TIER2_PROVIDER]
            if self._data.get(CONF_TIER2_PROVIDER) != new_provider:
                self._data.pop(CONF_TIER2_API_KEY, None)
                self._data.pop(CONF_TIER2_BASE_URL, None)
                self._data.pop(CONF_TIER2_MODEL, None)
            self._data[CONF_TIER2_PROVIDER] = new_provider
            return await self.async_step_tier2_settings()

        default_t2 = self._data.get(CONF_TIER2_PROVIDER, PROVIDER_GEMINI)
        return self.async_show_form(
            step_id="tier2_provider",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        CONF_TIER2_PROVIDER, default=default_t2
                    ): _provider_selector()
                }
            ),
        )

    async def async_step_tier2_settings(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Step 5 (optional): configure & validate separate Tier 2 settings."""
        provider_key = str(self._data.get(CONF_TIER2_PROVIDER, PROVIDER_GEMINI))
        spec = PROVIDER_REGISTRY[provider_key]
        errors: dict[str, str] = {}

        if user_input is not None:
            api_key = str(user_input.get(CONF_TIER2_API_KEY) or "").strip()
            base_url = (
                str(user_input.get(CONF_TIER2_BASE_URL) or "").strip()
                if spec.url_editable
                else (spec.default_base_url or "")
            )
            model = str(user_input.get(CONF_TIER2_MODEL) or spec.default_model).strip()

            try:
                await async_validate_qa(
                    async_get_clientsession(self.hass),
                    provider_key=provider_key,
                    api_key=api_key or None,
                    base_url=base_url or None,
                    model=model,
                )
            except ProviderAuthError:
                errors["base"] = "invalid_auth"
            except ProviderUnavailableError:
                errors["base"] = "cannot_connect"
            except ProviderError:
                errors["base"] = "unknown"
            else:
                self._data[CONF_TIER2_API_KEY] = api_key
                self._data[CONF_TIER2_BASE_URL] = base_url
                self._data[CONF_TIER2_MODEL] = model
                if self._reconfiguring:
                    return self._finish_flow()
                return await self.async_step_stt()

        defaults = user_input if user_input is not None else self._data
        return self.async_show_form(
            step_id="tier2_settings",
            data_schema=_settings_schema(
                provider_key,
                key_field=CONF_TIER2_API_KEY,
                url_field=CONF_TIER2_BASE_URL,
                model_field=CONF_TIER2_MODEL,
                defaults=defaults,
            ),
            errors=errors,
        )

    async def async_step_stt(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Single-form optional Speech-to-Text setup (Sarvam Saaras v4 / Gemini Live)."""
        if self._reconfiguring:
            self._reconfigure_section = "stt"
        errors: dict[str, str] = {}
        prev_provider = str(self._data.get(CONF_STT_PROVIDER, STT_DISABLED))
        prev_key = str(self._data.get(CONF_STT_API_KEY) or "").strip()
        prev_model = str(self._data.get(CONF_STT_MODEL) or "").strip()

        if user_input is not None:
            new_provider = str(user_input.get(CONF_STT_PROVIDER, STT_DISABLED))
            if new_provider == STT_DISABLED:
                self._data[CONF_STT_PROVIDER] = STT_DISABLED
                self._data.pop(CONF_STT_API_KEY, None)
                self._data.pop(CONF_STT_MODEL, None)
                return self._finish_flow()

            provider_changed = prev_provider != new_provider
            explicit_key = str(user_input.get(CONF_STT_API_KEY) or "").strip()
            explicit_model = str(user_input.get(CONF_STT_MODEL) or "").strip()

            # Never carry a previous provider's stored key or model across a switch.
            if provider_changed:
                if prev_key and explicit_key == prev_key:
                    explicit_key = ""
                if prev_model and explicit_model == prev_model:
                    explicit_model = ""

            inherited_key = _inherited_stt_key(self._data, new_provider)
            effective_key = explicit_key or inherited_key
            effective_model = explicit_model or default_stt_model(new_provider)

            if not effective_key:
                errors["base"] = "invalid_auth"
            else:
                try:
                    await async_validate_stt(
                        async_get_clientsession(self.hass),
                        provider_key=new_provider,
                        api_key=effective_key,
                        model=effective_model,
                    )
                except ProviderAuthError:
                    errors["base"] = "invalid_auth"
                except ProviderUnavailableError:
                    errors["base"] = "cannot_connect"
                except ProviderError:
                    errors["base"] = "unknown"
                else:
                    self._data[CONF_STT_PROVIDER] = new_provider
                    self._data[CONF_STT_API_KEY] = explicit_key
                    self._data[CONF_STT_MODEL] = effective_model
                    return self._finish_flow()

        defaults = user_input if user_input is not None else self._data
        default_provider = str(defaults.get(CONF_STT_PROVIDER, STT_DISABLED))
        default_key = str(defaults.get(CONF_STT_API_KEY) or "")
        default_model = str(defaults.get(CONF_STT_MODEL) or "")
        if user_input is not None and prev_provider != default_provider:
            if prev_key and default_key == prev_key:
                default_key = ""
            if prev_model and default_model == prev_model:
                default_model = ""

        key_marker: Any = (
            vol.Optional(CONF_STT_API_KEY, description={"suggested_value": default_key})
            if default_key
            else vol.Optional(CONF_STT_API_KEY)
        )
        model_marker: Any = (
            vol.Optional(CONF_STT_MODEL, description={"suggested_value": default_model})
            if default_model
            else vol.Optional(CONF_STT_MODEL)
        )

        return self.async_show_form(
            step_id="stt",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        CONF_STT_PROVIDER, default=default_provider
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=list(STT_PROVIDERS),
                            mode=selector.SelectSelectorMode.DROPDOWN,
                            translation_key="stt_provider",
                        )
                    ),
                    key_marker: selector.TextSelector(
                        selector.TextSelectorConfig(
                            type=selector.TextSelectorType.PASSWORD
                        )
                    ),
                    model_marker: selector.TextSelector(
                        selector.TextSelectorConfig(type=selector.TextSelectorType.TEXT)
                    ),
                }
            ),
            errors=errors,
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show a direct menu to reconfigure Tier 1, Tier 2, or STT independently."""
        self._reconfiguring = True
        entry = self._get_reconfigure_entry()
        self._data = dict(entry.data)
        return self.async_show_menu(
            step_id="reconfigure",
            menu_options=["user", "tier2_mode", "stt"],
        )

    async def async_step_reauth(self, entry_data: Mapping[str, Any]) -> ConfigFlowResult:
        """Start re-authentication when a provider returns HTTP 401/403."""
        self._data = dict(entry_data)
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm updated API key(s) and reload the entry."""
        entry = self._get_reauth_entry()
        provider_key = str(entry.data.get(CONF_TIER1_PROVIDER, PROVIDER_OPENROUTER))
        errors: dict[str, str] = {}

        if user_input is not None:
            new_key = str(user_input.get(CONF_TIER1_API_KEY) or "").strip()
            try:
                await async_validate_planner(
                    async_get_clientsession(self.hass),
                    provider_key=provider_key,
                    api_key=new_key or None,
                    base_url=entry.data.get(CONF_TIER1_BASE_URL),
                    model=entry.options.get(CONF_TIER1_MODEL)
                    or entry.data.get(CONF_TIER1_MODEL),
                )
            except ProviderAuthError:
                errors["base"] = "invalid_auth"
            except ProviderUnavailableError:
                errors["base"] = "cannot_connect"
            except ProviderError:
                errors["base"] = "unknown"
            else:
                return self.async_update_and_abort(
                    entry,
                    data_updates={CONF_TIER1_API_KEY: new_key},
                )

        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_TIER1_API_KEY): selector.TextSelector(
                        selector.TextSelectorConfig(
                            type=selector.TextSelectorType.PASSWORD
                        )
                    )
                }
            ),
            errors=errors,
        )

    def _finish_flow(self) -> ConfigFlowResult:
        if self._reconfiguring:
            entry = self._get_reconfigure_entry()
            # Drop stale model override(s) in options for the reconfigured section so
            # a provider switch never sends an old provider's model ID.
            drop_map: dict[str | None, tuple[str, ...]] = {
                "tier1": (CONF_TIER1_MODEL,),
                "tier2": (CONF_TIER2_MODEL,),
                "stt": (CONF_STT_MODEL,),
                None: (CONF_TIER1_MODEL, CONF_TIER2_MODEL, CONF_STT_MODEL),
            }
            drop_keys = drop_map.get(
                self._reconfigure_section,
                (CONF_TIER1_MODEL, CONF_TIER2_MODEL, CONF_STT_MODEL),
            )
            cleaned_options = {
                k: v for k, v in entry.options.items() if k not in drop_keys
            }
            return self.async_update_and_abort(
                entry,
                title=_entry_title(self._data),
                data=self._data,
                options=cleaned_options,
            )
        return self.async_create_entry(
            title=_entry_title(self._data),
            data=self._data,
        )


class SmartAssistOptionsFlow(OptionsFlow):
    """Runtime tuning & safety options for Smart Assist."""

    def __init__(self, config_entry: ConfigEntry) -> None:
        self._entry = config_entry

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        if user_input is not None:
            return self.async_create_entry(title="", data=user_input)

        data = self._entry.data
        opts = self._entry.options
        t1_provider = str(data.get(CONF_TIER1_PROVIDER, PROVIDER_OPENROUTER))
        t1_model_default = str(
            opts.get(CONF_TIER1_MODEL)
            or data.get(CONF_TIER1_MODEL)
            or PROVIDER_REGISTRY[t1_provider].default_model
        )
        t2_mode = str(data.get(CONF_TIER2_MODE, TIER2_DISABLED))

        fields: dict[Any, Any] = {
            vol.Optional(
                CONF_TIER0_ENABLED, default=bool(opts.get(CONF_TIER0_ENABLED, True))
            ): selector.BooleanSelector(),
            vol.Optional(
                CONF_PHRASE_CACHE_ENABLED,
                default=bool(opts.get(CONF_PHRASE_CACHE_ENABLED, True)),
            ): selector.BooleanSelector(),
            vol.Optional(CONF_TIER1_MODEL, default=t1_model_default): _model_selector(
                t1_provider
            ),
            vol.Optional(
                CONF_TIER1_THINKING,
                default=str(opts.get(CONF_TIER1_THINKING, THINKING_AUTO)),
            ): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=list(THINKING_OPTIONS),
                    mode=selector.SelectSelectorMode.DROPDOWN,
                    translation_key="thinking",
                )
            ),
            vol.Optional(
                CONF_TIER1_TIMEOUT,
                default=float(opts.get(CONF_TIER1_TIMEOUT, DEFAULT_TIER1_TIMEOUT)),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=2,
                    max=30,
                    step=1,
                    unit_of_measurement="s",
                    mode=selector.NumberSelectorMode.BOX,
                )
            ),
        }

        if t2_mode != TIER2_DISABLED:
            t2_provider = (
                str(data.get(CONF_TIER2_PROVIDER, t1_provider))
                if t2_mode == TIER2_SEPARATE
                else t1_provider
            )
            t2_model_default = str(
                opts.get(CONF_TIER2_MODEL)
                or data.get(CONF_TIER2_MODEL)
                or PROVIDER_REGISTRY[t2_provider].default_model
            )
            fields[vol.Optional(CONF_TIER2_MODEL, default=t2_model_default)] = (
                _model_selector(t2_provider)
            )
            fields[
                vol.Optional(
                    CONF_TIER2_WEB_SEARCH,
                    default=bool(opts.get(CONF_TIER2_WEB_SEARCH, True)),
                )
            ] = selector.BooleanSelector()

        stt_provider = str(data.get(CONF_STT_PROVIDER, STT_DISABLED))
        if stt_provider != STT_DISABLED:
            stt_model_default = str(
                opts.get(CONF_STT_MODEL)
                or data.get(CONF_STT_MODEL)
                or default_stt_model(stt_provider)
            )
            fields[vol.Optional(CONF_STT_MODEL, default=stt_model_default)] = (
                _stt_model_selector(stt_provider)
            )
            fields[
                vol.Optional(
                    CONF_STT_VOCAB_ENABLED,
                    default=bool(opts.get(CONF_STT_VOCAB_ENABLED, True)),
                )
            ] = selector.BooleanSelector()

        fields.update(
            {
                vol.Optional(
                    CONF_ALLOW_WHOLE_HOME,
                    default=bool(opts.get(CONF_ALLOW_WHOLE_HOME, False)),
                ): selector.BooleanSelector(),
                vol.Optional(
                    CONF_SCHEDULES_ENABLED,
                    default=bool(opts.get(CONF_SCHEDULES_ENABLED, True)),
                ): selector.BooleanSelector(),
                vol.Optional(
                    CONF_DAILY_TOKEN_BUDGET,
                    default=int(opts.get(CONF_DAILY_TOKEN_BUDGET, 0)),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0,
                        max=10_000_000,
                        step=1000,
                        mode=selector.NumberSelectorMode.BOX,
                    )
                ),
            }
        )

        return self.async_show_form(step_id="init", data_schema=vol.Schema(fields))
