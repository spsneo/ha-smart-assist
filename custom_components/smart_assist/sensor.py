"""Sensor platform for Smart Assist (scheduled voice tasks & diagnostic latency)."""

from __future__ import annotations

from typing import Any

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.const import EntityCategory, UnitOfTime
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import SmartAssistConfigEntry
from .const import DOMAIN


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: SmartAssistConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Smart Assist sensors."""
    async_add_entities(
        [
            SmartAssistScheduledTasksSensor(config_entry),
            SmartAssistLastLatencySensor(config_entry),
        ]
    )


def _device_info(entry: SmartAssistConfigEntry) -> DeviceInfo:
    return DeviceInfo(
        identifiers={(DOMAIN, entry.entry_id)},
        name=entry.title,
        manufacturer="Smart Assist",
        model="Hybrid Voice Pipeline",
        entry_type=DeviceEntryType.SERVICE,
    )


class SmartAssistScheduledTasksSensor(SensorEntity):
    """Reports the number and summary of active voice-scheduled tasks."""

    _attr_has_entity_name = True
    _attr_translation_key = "scheduled_tasks"
    _attr_icon = "mdi:calendar-clock"
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_should_poll = False

    def __init__(self, entry: SmartAssistConfigEntry) -> None:
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_scheduled_tasks"
        self._attr_device_info = _device_info(entry)

    @property
    def native_value(self) -> int:
        return len(self._entry.runtime_data.scheduler.list_tasks())

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        tasks = self._entry.runtime_data.scheduler.list_tasks()
        return {"tasks": [t.to_attribute_dict() for t in tasks]}

    async def async_added_to_hass(self) -> None:
        @callback
        def _on_scheduler_update() -> None:
            self.async_write_ha_state()

        unsub = self._entry.runtime_data.scheduler.add_listener(_on_scheduler_update)
        self.async_on_remove(unsub)


class SmartAssistLastLatencySensor(SensorEntity):
    """Diagnostic sensor recording each turn's end-to-end latency in milliseconds."""

    _attr_has_entity_name = True
    _attr_translation_key = "last_latency"
    _attr_icon = "mdi:timer-outline"
    _attr_device_class = SensorDeviceClass.DURATION
    _attr_native_unit_of_measurement = UnitOfTime.MILLISECONDS
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_should_poll = False

    def __init__(self, entry: SmartAssistConfigEntry) -> None:
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_last_latency"
        self._attr_device_info = _device_info(entry)

    @property
    def native_value(self) -> float | None:
        traces = self._entry.runtime_data.traces
        if not traces:
            return None
        val = traces[-1].get("latency_ms")
        return float(val) if isinstance(val, int | float) else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        traces = self._entry.runtime_data.traces
        if not traces:
            return {}
        last = traces[-1]
        tokens = last.get("tokens") or {}
        return {
            "tier": last.get("tier"),
            "model": last.get("model"),
            "outcome": last.get("outcome"),
            "plan_in_tokens": tokens.get("plan_in", 0),
            "plan_cached_tokens": tokens.get("plan_cached", 0),
            "plan_out_tokens": tokens.get("plan_out", 0),
            "learned_phrase": bool(last.get("learned_phrase", False)),
        }

    async def async_added_to_hass(self) -> None:
        @callback
        def _on_trace_update() -> None:
            self.async_write_ha_state()

        unsub = self._entry.runtime_data.add_trace_listener(_on_trace_update)
        self.async_on_remove(unsub)
