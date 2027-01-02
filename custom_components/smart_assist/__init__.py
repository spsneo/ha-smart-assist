"""Smart Assist Home Assistant custom integration."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import probatio as vol
from homeassistant.components.conversation import DOMAIN as CONVERSATION_DOMAIN
from homeassistant.components.homeassistant.exposed_entities import (
    async_listen_entity_updates,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_STATE_CHANGED, Platform
from homeassistant.core import (
    CALLBACK_TYPE,
    Event,
    EventStateChangedData,
    HomeAssistant,
    ServiceCall,
    callback,
)
from homeassistant.helpers import (
    area_registry as ar,
)
from homeassistant.helpers import (
    device_registry as dr,
)
from homeassistant.helpers import (
    entity_registry as er,
)
from homeassistant.helpers import (
    floor_registry as fr,
)
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.storage import Store

from .budget import DailyTokenBudget
from .const import (
    CONF_DAILY_TOKEN_BUDGET,
    CONF_SCHEDULES_ENABLED,
    CONF_STT_API_KEY,
    CONF_STT_MODEL,
    CONF_STT_PROVIDER,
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
    PROVIDER_GEMINI,
    PROVIDER_OPENROUTER,
    PROVIDER_SARVAM,
    SERVICE_CANCEL_SCHEDULE,
    SERVICE_CLEAR_PHRASE_CACHE,
    STT_DISABLED,
    STT_PROVIDER_GEMINI,
    STT_PROVIDER_SARVAM,
    THINKING_AUTO,
    TIER2_DISABLED,
    TIER2_SAME_AS_TIER1,
    TIER2_SEPARATE,
    TRACE_LENGTH,
)
from .core.home_tree import HomeTree, build_home_vocabulary
from .core.policy import ResolvedOp
from .core.session import PhraseCache, SessionStore
from .executor import Executor
from .ha_bridge import compile_home_tree
from .providers import (
    PlannerProvider,
    QaProvider,
    SttProvider,
    build_planner,
    build_qa_provider,
    build_stt_provider,
    default_stt_model,
    system_prompt,
)
from .scheduler import VoiceScheduler

PLATFORMS: list[Platform] = [Platform.CONVERSATION, Platform.SENSOR, Platform.STT]
PHRASE_STORAGE_VERSION = 1
PHRASE_SAVE_DELAY_S = 5.0

type SmartAssistConfigEntry = ConfigEntry[SmartAssistRuntimeData]


@dataclass(slots=True)
class SmartAssistRuntimeData:
    """Live runtime objects bound to a single Smart Assist config entry."""

    entry: SmartAssistConfigEntry
    planner: PlannerProvider
    qa: QaProvider | None
    local_summarizer: QaProvider
    sessions: SessionStore
    phrase_cache: PhraseCache
    phrase_store: Store[list[dict[str, Any]]]
    budget: DailyTokenBudget
    scheduler: VoiceScheduler
    executor: Executor
    stt: SttProvider | None = None
    traces: deque[dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=TRACE_LENGTH)
    )
    stt_traces: deque[dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=TRACE_LENGTH)
    )
    _trace_listeners: list[Callable[[], None]] = field(default_factory=list)
    _cached_tree: HomeTree | None = None
    _cached_prompt: str | None = None
    _cached_vocab: tuple[str, ...] | None = None

    def get_home_tree(self, hass: HomeAssistant) -> tuple[HomeTree, str]:
        """Return cached (HomeTree, static_system_prompt), compiling only on miss."""
        if self._cached_tree is None or self._cached_prompt is None:
            tree = compile_home_tree(hass)
            self._cached_tree = tree
            self._cached_prompt = system_prompt(tree)
            self._cached_vocab = None
        return self._cached_tree, self._cached_prompt

    def get_home_vocabulary(self, hass: HomeAssistant) -> tuple[str, ...]:
        """Return cached prioritized STT custom vocabulary from HomeTree."""
        tree, _ = self.get_home_tree(hass)
        if self._cached_vocab is None:
            self._cached_vocab = build_home_vocabulary(tree)
        return self._cached_vocab

    def invalidate_home_tree(self) -> None:
        self._cached_tree = None
        self._cached_prompt = None
        self._cached_vocab = None

    def record_stt_trace(self, trace: dict[str, Any]) -> None:
        self.stt_traces.append(trace)

    def add_trace_listener(self, cb: Callable[[], None]) -> CALLBACK_TYPE:
        self._trace_listeners.append(cb)

        @callback
        def _unsub() -> None:
            if cb in self._trace_listeners:
                self._trace_listeners.remove(cb)

        return _unsub

    def record_trace(self, trace: dict[str, Any]) -> None:
        self.traces.append(trace)
        for cb in list(self._trace_listeners):
            cb()

    def schedule_phrase_cache_save(self) -> None:
        self.phrase_store.async_delay_save(
            self.phrase_cache.to_storage, PHRASE_SAVE_DELAY_S
        )


def _build_runtime_qa(
    hass: HomeAssistant,
    entry: SmartAssistConfigEntry,
) -> QaProvider | None:
    data = entry.data
    opts = entry.options
    mode = data.get(CONF_TIER2_MODE, TIER2_DISABLED)
    if mode == TIER2_DISABLED:
        return None

    session = async_get_clientsession(hass)
    web_search = bool(opts.get(CONF_TIER2_WEB_SEARCH, True))

    if mode == TIER2_SAME_AS_TIER1:
        t1_provider = data.get(CONF_TIER1_PROVIDER, PROVIDER_OPENROUTER)
        t2_model = (
            opts.get(CONF_TIER2_MODEL)
            or data.get(CONF_TIER2_MODEL)
            or opts.get(CONF_TIER1_MODEL)
            or data.get(CONF_TIER1_MODEL)
        )
        return build_qa_provider(
            session,
            provider_key=t1_provider,
            model=t2_model,
            api_key=data.get(CONF_TIER1_API_KEY),
            base_url=data.get(CONF_TIER1_BASE_URL),
            allow_web_search=web_search,
        )

    if mode == TIER2_SEPARATE:
        t2_provider = data.get(CONF_TIER2_PROVIDER)
        if not t2_provider:
            return None
        t2_model = opts.get(CONF_TIER2_MODEL) or data.get(CONF_TIER2_MODEL)
        return build_qa_provider(
            session,
            provider_key=t2_provider,
            model=t2_model,
            api_key=data.get(CONF_TIER2_API_KEY),
            base_url=data.get(CONF_TIER2_BASE_URL),
            allow_web_search=web_search,
        )

    return None


def resolve_stt_api_key(data: Mapping[str, Any], stt_provider: str) -> str:
    """Resolve the effective STT API key, reusing a matching Tier 1/2 key if blank."""
    explicit = str(data.get(CONF_STT_API_KEY) or "").strip()
    if explicit:
        return explicit

    matching_llm_provider: str | None = None
    if stt_provider == STT_PROVIDER_GEMINI:
        matching_llm_provider = PROVIDER_GEMINI
    elif stt_provider == STT_PROVIDER_SARVAM:
        matching_llm_provider = PROVIDER_SARVAM

    if matching_llm_provider is not None:
        if data.get(CONF_TIER1_PROVIDER) == matching_llm_provider:
            t1_key = str(data.get(CONF_TIER1_API_KEY) or "").strip()
            if t1_key:
                return t1_key
        if (
            data.get(CONF_TIER2_MODE) == TIER2_SEPARATE
            and data.get(CONF_TIER2_PROVIDER) == matching_llm_provider
        ):
            t2_key = str(data.get(CONF_TIER2_API_KEY) or "").strip()
            if t2_key:
                return t2_key
    return ""


def _build_runtime_stt(
    hass: HomeAssistant,
    entry: SmartAssistConfigEntry,
) -> SttProvider | None:
    data = entry.data
    opts = entry.options
    stt_provider = str(data.get(CONF_STT_PROVIDER, STT_DISABLED))
    if stt_provider == STT_DISABLED:
        ent_reg = er.async_get(hass)
        stale_entity_id = ent_reg.async_get_entity_id(
            Platform.STT, DOMAIN, f"{entry.entry_id}_stt"
        )
        if stale_entity_id:
            ent_reg.async_remove(stale_entity_id)
        return None

    api_key = resolve_stt_api_key(data, stt_provider)
    if not api_key:
        return None

    model = (
        str(opts.get(CONF_STT_MODEL) or "").strip()
        or str(data.get(CONF_STT_MODEL) or "").strip()
        or default_stt_model(stt_provider)
    )
    return build_stt_provider(
        async_get_clientsession(hass),
        provider_key=stt_provider,
        api_key=api_key,
        model=model,
    )


def _async_register_services(hass: HomeAssistant) -> None:
    """Register domain-level management services once."""
    if not hass.services.has_service(DOMAIN, SERVICE_CLEAR_PHRASE_CACHE):

        async def _handle_clear_cache(_call: ServiceCall) -> None:
            for entry in hass.config_entries.async_loaded_entries(DOMAIN):
                runtime: SmartAssistRuntimeData = entry.runtime_data
                runtime.phrase_cache.clear()
                await runtime.phrase_store.async_save([])

        hass.services.async_register(
            DOMAIN,
            SERVICE_CLEAR_PHRASE_CACHE,
            _handle_clear_cache,
            schema=vol.Schema({}),
        )

    if not hass.services.has_service(DOMAIN, SERVICE_CANCEL_SCHEDULE):

        async def _handle_cancel_schedule(call: ServiceCall) -> None:
            timer_id: str | None = call.data.get("schedule_id")
            for entry in hass.config_entries.async_loaded_entries(DOMAIN):
                runtime: SmartAssistRuntimeData = entry.runtime_data
                await runtime.scheduler.cancel(timer_id)

        hass.services.async_register(
            DOMAIN,
            SERVICE_CANCEL_SCHEDULE,
            _handle_cancel_schedule,
            schema=vol.Schema({vol.Optional("schedule_id"): str}),
        )


async def _async_update_listener(
    hass: HomeAssistant, entry: SmartAssistConfigEntry
) -> None:
    """Reload Smart Assist cleanly whenever options or reconfigured data change."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_setup_entry(hass: HomeAssistant, entry: SmartAssistConfigEntry) -> bool:
    """Set up Smart Assist from a config entry."""
    data = entry.data
    opts = entry.options
    http_session = async_get_clientsession(hass)

    t1_provider = data.get(CONF_TIER1_PROVIDER, PROVIDER_OPENROUTER)
    t1_model = opts.get(CONF_TIER1_MODEL) or data.get(CONF_TIER1_MODEL)
    t1_thinking = opts.get(CONF_TIER1_THINKING, THINKING_AUTO)
    t1_timeout = float(opts.get(CONF_TIER1_TIMEOUT, DEFAULT_TIER1_TIMEOUT))

    planner = build_planner(
        http_session,
        provider_key=t1_provider,
        model=t1_model,
        api_key=data.get(CONF_TIER1_API_KEY),
        base_url=data.get(CONF_TIER1_BASE_URL),
        thinking=t1_thinking,
        timeout_s=t1_timeout,
        affinity_id=entry.entry_id,
    )
    qa = _build_runtime_qa(hass, entry)
    local_summarizer = qa or build_qa_provider(
        http_session,
        provider_key=t1_provider,
        model=t1_model,
        api_key=data.get(CONF_TIER1_API_KEY),
        base_url=data.get(CONF_TIER1_BASE_URL),
        allow_web_search=False,
        timeout_s=t1_timeout,
    )

    phrase_cache = PhraseCache()
    phrase_store: Store[list[dict[str, Any]]] = Store(
        hass, PHRASE_STORAGE_VERSION, f"{DOMAIN}.{entry.entry_id}.phrases"
    )
    stored_phrases = await phrase_store.async_load()
    phrase_cache.load_storage(stored_phrases)

    budget = DailyTokenBudget(
        hass,
        entry.entry_id,
        daily_limit=int(opts.get(CONF_DAILY_TOKEN_BUDGET, 0)),
    )
    await budget.async_load()

    executor_holder: list[Executor] = []

    async def _run_scheduled_op(op: ResolvedOp) -> None:
        if executor_holder:
            await executor_holder[0].async_execute_op(op, compile_home_tree(hass))

    scheduler = VoiceScheduler(hass, entry.entry_id, _run_scheduled_op)
    executor = Executor(
        hass,
        scheduler=scheduler,
        schedules_enabled=bool(opts.get(CONF_SCHEDULES_ENABLED, True)),
    )
    executor_holder.append(executor)
    await scheduler.async_load()

    stt_provider = _build_runtime_stt(hass, entry)

    entry.runtime_data = SmartAssistRuntimeData(
        entry=entry,
        planner=planner,
        qa=qa,
        local_summarizer=local_summarizer,
        sessions=SessionStore(),
        phrase_cache=phrase_cache,
        phrase_store=phrase_store,
        budget=budget,
        scheduler=scheduler,
        executor=executor,
        stt=stt_provider,
    )

    @callback
    def _on_topology_event(_event: Event[Any]) -> None:
        entry.runtime_data.invalidate_home_tree()

    @callback
    def _on_exposed_change() -> None:
        entry.runtime_data.invalidate_home_tree()

    @callback
    def _on_state_add_or_remove(event: Event[EventStateChangedData]) -> None:
        if event.data["old_state"] is None or event.data["new_state"] is None:
            entry.runtime_data.invalidate_home_tree()

    for evt in (
        ar.EVENT_AREA_REGISTRY_UPDATED,
        fr.EVENT_FLOOR_REGISTRY_UPDATED,
        er.EVENT_ENTITY_REGISTRY_UPDATED,
        dr.EVENT_DEVICE_REGISTRY_UPDATED,
    ):
        entry.async_on_unload(hass.bus.async_listen(evt, _on_topology_event))
    entry.async_on_unload(
        hass.bus.async_listen(EVENT_STATE_CHANGED, _on_state_add_or_remove)
    )
    entry.async_on_unload(
        async_listen_entity_updates(hass, CONVERSATION_DOMAIN, _on_exposed_change)
    )

    _async_register_services(hass)
    entry.async_on_unload(entry.add_update_listener(_async_update_listener))
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: SmartAssistConfigEntry) -> bool:
    """Unload a Smart Assist config entry cleanly without leaking timers or stores."""
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if not unload_ok:
        return False

    runtime = entry.runtime_data
    await runtime.scheduler.async_unload()
    await runtime.budget.async_flush()
    await runtime.phrase_store.async_save(runtime.phrase_cache.to_storage())
    await runtime.planner.async_close()
    if runtime.qa is not None:
        await runtime.qa.async_close()
    if runtime.local_summarizer is not runtime.qa:
        await runtime.local_summarizer.async_close()
    if runtime.stt is not None:
        await runtime.stt.async_close()

    remaining = [
        e
        for e in hass.config_entries.async_loaded_entries(DOMAIN)
        if e.entry_id != entry.entry_id
    ]
    if not remaining:
        if hass.services.has_service(DOMAIN, SERVICE_CLEAR_PHRASE_CACHE):
            hass.services.async_remove(DOMAIN, SERVICE_CLEAR_PHRASE_CACHE)
        if hass.services.has_service(DOMAIN, SERVICE_CANCEL_SCHEDULE):
            hass.services.async_remove(DOMAIN, SERVICE_CANCEL_SCHEDULE)

    return True
