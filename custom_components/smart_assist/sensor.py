"""Sensor platform for Smart Assist (live count & details of scheduled voice tasks)."""

from __future__ import annotations

from typing import Any

from homeassistant.components.sensor import SensorEntity, SensorStateClass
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
    """Set up the Smart Assist active-schedules sensor."""
    async_add_entities([SmartAssistScheduledTasksSensor(config_entry)])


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
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer="Smart Assist",
            model="Hybrid Voice Pipeline",
            entry_type=DeviceEntryType.SERVICE,
        )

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
