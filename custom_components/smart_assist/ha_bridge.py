"""Home Assistant registry bridge for Smart Assist.

Compiles only Assist-exposed entities into the static Short-Handle Home Graph
and resolves local room context (`heard_in`), time, and weather without leaking
unexposed entities to any AI model.
"""

from __future__ import annotations

import re

from homeassistant.components.conversation import DOMAIN as CONVERSATION_DOMAIN
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.core import HomeAssistant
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
from homeassistant.util import dt as dt_util

from .core.home_tree import (
    CONTROLLABLE_DOMAINS,
    SECURITY_DOMAINS,
    DeviceSpec,
    FloorSpec,
    HomeInput,
    HomeTree,
    RoomSpec,
    SensorSpec,
)

_AIR_QUALITY_CLASSES: frozenset[str] = frozenset(
    {
        "aqi",
        "pm1",
        "pm25",
        "pm10",
        "carbon_dioxide",
        "carbon_monoxide",
        "volatile_organic_compounds",
        "volatile_organic_compounds_parts",
        "nitrogen_dioxide",
        "ozone",
        "sulphur_dioxide",
    }
)
_ENERGY_CLASSES: frozenset[str] = frozenset({"power", "energy", "current", "voltage"})
_OPENING_BINARY_CLASSES: frozenset[str] = frozenset(
    {"door", "window", "garage_door", "opening", "lock"}
)
_PRESENCE_BINARY_CLASSES: frozenset[str] = frozenset({"occupancy", "presence", "motion"})
_AIR_QUALITY_NAME_RE = re.compile(
    r"\b(?:aqi|pm\s*2\.?5|pm\s*10|co2|voc|tvoc|air\s*quality)\b", re.IGNORECASE
)


def _classify_sensor_metric(
    domain: str, device_class: str | None, name: str
) -> str | None:
    """Map an HA read-only entity to a Smart Assist metric bucket, or None to skip."""
    if domain == "weather":
        return "weather"
    if domain == "person":
        return "presence"
    if domain == "binary_sensor":
        if device_class in _OPENING_BINARY_CLASSES:
            return "openings"
        if device_class in _PRESENCE_BINARY_CLASSES:
            return "presence"
        return None
    if domain == "sensor":
        if device_class in _AIR_QUALITY_CLASSES or _AIR_QUALITY_NAME_RE.search(name):
            return "air_quality"
        if device_class == "temperature":
            return "temperature"
        if device_class == "humidity":
            return "humidity"
        if device_class in _ENERGY_CLASSES:
            return "energy"
    return None


def _clean_name(raw: str | None, fallback: str) -> str:
    cleaned = " ".join((raw or "").split())
    return cleaned or fallback


def _clean_aliases(raw: object) -> tuple[str, ...]:
    if not raw or not isinstance(raw, set | list | tuple | frozenset):
        return ()
    return tuple(
        sorted({" ".join(a.split()) for a in raw if isinstance(a, str) and a.strip()})
    )


def compile_home_tree(hass: HomeAssistant) -> HomeTree:
    """Compile all Assist-exposed floors, areas, devices, and sensors into HomeTree."""
    floor_reg = fr.async_get(hass)
    area_reg = ar.async_get(hass)
    ent_reg = er.async_get(hass)
    dev_reg = dr.async_get(hass)

    floors = tuple(
        FloorSpec(
            id=fl.floor_id,
            name=_clean_name(fl.name, fl.floor_id),
            aliases=_clean_aliases(fl.aliases),
        )
        for fl in floor_reg.async_list_floors()
    )

    rooms = tuple(
        RoomSpec(
            id=area.id,
            name=_clean_name(area.name, area.id),
            aliases=_clean_aliases(area.aliases),
            floor_id=area.floor_id,
        )
        for area in area_reg.async_list_areas()
    )

    devices: list[DeviceSpec] = []
    sensors: list[SensorSpec] = []

    for state in hass.states.async_all():
        entity_id = state.entity_id
        if not async_should_expose(hass, CONVERSATION_DOMAIN, entity_id):
            continue

        ent_entry = ent_reg.async_get(entity_id)
        if ent_entry is not None:
            if ent_entry.disabled_by is not None:
                continue
            if ent_entry.entity_category is not None:
                continue

        room_id: str | None = None
        aliases: tuple[str, ...] = ()
        reg_device_class: str | None = None

        if ent_entry is not None:
            room_id = ent_entry.area_id
            aliases = _clean_aliases(ent_entry.aliases)
            reg_device_class = ent_entry.device_class or ent_entry.original_device_class
            if (
                room_id is None
                and ent_entry.device_id
                and (dev_entry := dev_reg.async_get(ent_entry.device_id))
            ):
                room_id = dev_entry.area_id

        name = _clean_name(state.name, entity_id)
        attr_dc = state.attributes.get("device_class")
        device_class = attr_dc if isinstance(attr_dc, str) else reg_device_class
        domain = state.domain

        if domain in CONTROLLABLE_DOMAINS or domain in SECURITY_DOMAINS:
            devices.append(
                DeviceSpec(
                    entity_id=entity_id,
                    name=name,
                    domain=domain,
                    room_id=room_id,
                    aliases=aliases,
                    device_class=device_class,
                )
            )
            continue

        if metric := _classify_sensor_metric(domain, device_class, name):
            sensors.append(
                SensorSpec(
                    entity_id=entity_id,
                    name=name,
                    domain=domain,
                    metric=metric,
                    room_id=room_id,
                    aliases=aliases,
                    device_class=device_class,
                )
            )

    return HomeTree.compile(
        HomeInput(
            floors=floors,
            rooms=rooms,
            devices=tuple(devices),
            sensors=tuple(sensors),
        )
    )


def resolve_heard_in(
    hass: HomeAssistant,
    satellite_id: str | None,
    device_id: str | None,
) -> str | None:
    """Resolve the Home Assistant area_id where a voice command originated."""
    ent_reg = er.async_get(hass)
    dev_reg = dr.async_get(hass)

    if satellite_id and (ent_entry := ent_reg.async_get(satellite_id)):
        if ent_entry.area_id:
            return ent_entry.area_id
        if (
            ent_entry.device_id
            and (dev_entry := dev_reg.async_get(ent_entry.device_id))
            and dev_entry.area_id
        ):
            return dev_entry.area_id

    if device_id and (dev_entry := dev_reg.async_get(device_id)):
        return dev_entry.area_id

    return None


def format_now_label() -> str:
    """Compact local clock string for the dynamic prompt suffix (e.g. 'Mon 19:45')."""
    return dt_util.now().strftime("%a %H:%M")


def answer_local_ha_data(hass: HomeAssistant, ha_data: str) -> str:
    """Answer instant local Home Assistant time or weather queries in 0 ms."""
    if ha_data == "time":
        now = dt_util.now()
        hour = now.strftime("%I").lstrip("0") or "12"
        minute = now.strftime("%M")
        ampm = now.strftime("%p")
        day_str = now.strftime("%A, %B")
        return f"It's {hour}:{minute} {ampm} on {day_str} {now.day}."

    if ha_data == "weather":
        candidates = [
            st
            for st in hass.states.async_all("weather")
            if st.state not in ("unavailable", "unknown")
        ]
        exposed = [
            st
            for st in candidates
            if async_should_expose(hass, CONVERSATION_DOMAIN, st.entity_id)
        ]
        chosen = exposed[0] if exposed else (candidates[0] if candidates else None)
        if chosen is None:
            return "I couldn't find an active weather entity in Home Assistant."

        condition = chosen.state.replace("-", " ").replace("_", " ")
        temp = chosen.attributes.get("temperature")
        unit = chosen.attributes.get("temperature_unit", "")
        humidity = chosen.attributes.get("humidity")
        parts: list[str] = [f"Currently it's {condition}"]
        if temp is not None:
            parts[0] += f" at {temp}{unit}"
        if humidity is not None:
            parts.append(f"with {humidity}% humidity")
        return " ".join(parts) + "."

    return "I couldn't find that local Home Assistant information."
