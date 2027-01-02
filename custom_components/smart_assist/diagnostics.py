"""Diagnostics support for Smart Assist (Download diagnostics in HA UI)."""

from __future__ import annotations

from typing import Any

from homeassistant.components.diagnostics import async_redact_data
from homeassistant.core import HomeAssistant

from . import SmartAssistConfigEntry
from .const import (
    CONF_STT_API_KEY,
    CONF_STT_VOCAB_ENABLED,
    CONF_TIER1_API_KEY,
    CONF_TIER2_API_KEY,
)

TO_REDACT: frozenset[str] = frozenset(
    {CONF_STT_API_KEY, CONF_TIER1_API_KEY, CONF_TIER2_API_KEY}
)


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant,
    entry: SmartAssistConfigEntry,
) -> dict[str, Any]:
    """Return redacted config, Home Graph stats, PhraseCache, schedules, and traces."""
    runtime = entry.runtime_data
    tree, _ = runtime.get_home_tree(hass)
    vocab_enabled = bool(entry.options.get(CONF_STT_VOCAB_ENABLED, True))
    vocab = runtime.get_home_vocabulary(hass) if vocab_enabled else ()

    return {
        "entry": {
            "title": entry.title,
            "version": entry.version,
            "data": async_redact_data(dict(entry.data), TO_REDACT),
            "options": dict(entry.options),
        },
        "home_tree": {
            "fingerprint": tree.fingerprint,
            "floors": len(tree.floors),
            "rooms": len(tree.rooms),
            "devices": len(tree.devices),
            "sensors": len(tree.sensors),
        },
        "stt": {
            "enabled": runtime.stt is not None,
            "provider": runtime.stt.provider_key if runtime.stt else None,
            "model": runtime.stt.model if runtime.stt else None,
            "vocabulary_enabled": vocab_enabled,
            "vocabulary_terms": len(vocab),
            "vocabulary": list(vocab),
            "traces": list(runtime.stt_traces),
        },
        "budget": {
            "daily_limit": runtime.budget.daily_limit,
            "used_tokens": runtime.budget.used_tokens,
            "remaining_tokens": runtime.budget.remaining_tokens,
        },
        "phrase_cache": {
            "count": len(runtime.phrase_cache),
            "entries": runtime.phrase_cache.to_storage(),
        },
        "scheduled_tasks": [
            t.to_attribute_dict() for t in runtime.scheduler.list_tasks()
        ],
        "traces": list(runtime.traces),
    }
