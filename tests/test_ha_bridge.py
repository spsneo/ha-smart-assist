"""Tests for Home Assistant registry bridge (exposure, aliases, heard_in, local data)."""

from __future__ import annotations

from homeassistant.components.conversation import DOMAIN as CONVERSATION_DOMAIN
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.const import EntityCategory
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
from pytest_homeassistant.common import MockConfigEntry

from custom_components.smart_assist.ha_bridge import (
    answer_local_ha_data,
    compile_home_tree,
    format_now_label,
    resolve_heard_in,
)


async def test_compile_home_tree_respects_assist_exposure_and_categories(
    ha_ready: HomeAssistant,
) -> None:
    hass = ha_ready
    floor_reg = fr.async_get(hass)
    area_reg = ar.async_get(hass)
    ent_reg = er.async_get(hass)
    dev_reg = dr.async_get(hass)

    entry = MockConfigEntry(domain="test_domain", data={})
    entry.add_to_hass(hass)

    ground = floor_reg.async_create("Ground Floor", aliases={"Downstairs"})
    living = area_reg.async_create(
        "Living Room", aliases={"Hall"}, floor_id=ground.floor_id
    )
    device = dev_reg.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("test_domain", "dev1")},
        name="Living Sensor Hub",
    )
    dev_reg.async_update_device(device.id, area_id=living.id)

    # Exposed controllable light (inherits area from device; leading spaces stripped)
    e_light = ent_reg.async_get_or_create(
        "light", "test_domain", "l1", device_id=device.id
    )
    ent_reg.async_update_entity(e_light.entity_id, aliases={"  Main Bulb  "})
    hass.states.async_set(
        e_light.entity_id, "off", {"friendly_name": "  Ceiling   Light  "}
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, e_light.entity_id, True)

    # Explicitly unexposed light -> MUST NOT enter HomeTree
    hass.states.async_set("light.secret", "off", {"friendly_name": "Secret Light"})
    async_expose_entity(hass, CONVERSATION_DOMAIN, "light.secret", False)

    # Diagnostic sensor -> MUST NOT enter HomeTree even if exposed
    e_diag = ent_reg.async_get_or_create(
        "sensor",
        "test_domain",
        "diag1",
        entity_category=EntityCategory.DIAGNOSTIC,
    )
    hass.states.async_set(
        e_diag.entity_id,
        "42",
        {"friendly_name": "CPU Temp", "device_class": "temperature"},
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, e_diag.entity_id, True)

    # Exposed lock -> marked security=True
    hass.states.async_set("lock.front_door", "locked", {"friendly_name": "Front Door"})
    async_expose_entity(hass, CONVERSATION_DOMAIN, "lock.front_door", True)

    # Exposed PM2.5 sensor -> classified as air_quality
    e_pm = ent_reg.async_get_or_create(
        "sensor", "test_domain", "pm25", device_id=device.id
    )
    hass.states.async_set(
        e_pm.entity_id, "35", {"friendly_name": "Living PM2.5", "device_class": "pm25"}
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, e_pm.entity_id, True)

    # Exposed door binary_sensor -> classified as openings
    hass.states.async_set(
        "binary_sensor.balcony_door",
        "off",
        {"friendly_name": "Balcony Door", "device_class": "door"},
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, "binary_sensor.balcony_door", True)

    # Exposed noisy signal sensor -> skipped
    hass.states.async_set(
        "sensor.wifi_rssi",
        "-55",
        {"friendly_name": "WiFi Signal", "device_class": "signal_strength"},
    )
    async_expose_entity(hass, CONVERSATION_DOMAIN, "sensor.wifi_rssi", True)

    tree = compile_home_tree(hass)
    assert tree.resolve_floor(ground.floor_id) is not None
    room = tree.resolve_room(living.id)
    assert room is not None and "Hall" in room.aliases

    light_dev = tree.resolve_device(e_light.entity_id)
    assert light_dev is not None
    assert light_dev.room_id == living.id
    assert "Main Bulb" in light_dev.aliases

    assert tree.resolve_device("light.secret") is None
    assert tree.resolve_sensor(e_diag.entity_id) is None
    assert tree.resolve_sensor("sensor.wifi_rssi") is None

    lock_dev = tree.resolve_device("lock.front_door")
    assert lock_dev is not None and lock_dev.security is True

    pm_sen = tree.resolve_sensor(e_pm.entity_id)
    assert pm_sen is not None and pm_sen.metric == "air_quality"
    door_sen = tree.resolve_sensor("binary_sensor.balcony_door")
    assert door_sen is not None and door_sen.metric == "openings"


async def test_resolve_heard_in_and_local_ha_data(ha_ready: HomeAssistant) -> None:
    hass = ha_ready
    area_reg = ar.async_get(hass)
    ent_reg = er.async_get(hass)
    dev_reg = dr.async_get(hass)
    entry = MockConfigEntry(domain="test_domain", data={})
    entry.add_to_hass(hass)

    bedroom = area_reg.async_create("Bedroom")
    study = area_reg.async_create("Study")

    sat_dev = dev_reg.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("test_domain", "sat_dev")},
        name="Bedroom Voice Satellite",
    )
    dev_reg.async_update_device(sat_dev.id, area_id=bedroom.id)
    sat_ent = ent_reg.async_get_or_create(
        "assist_satellite", "test_domain", "sat1", device_id=sat_dev.id
    )

    # Inherits area from satellite's device
    assert resolve_heard_in(hass, sat_ent.entity_id, None) == bedroom.id
    # Direct entity area takes precedence
    ent_reg.async_update_entity(sat_ent.entity_id, name="Study Mic", area_id=study.id)
    assert resolve_heard_in(hass, sat_ent.entity_id, sat_dev.id) == study.id
    # Falls back to device_id when satellite_id is None
    assert resolve_heard_in(hass, None, sat_dev.id) == bedroom.id
    assert resolve_heard_in(hass, None, None) is None

    assert ":" in format_now_label()
    time_ans = answer_local_ha_data(hass, "time")
    assert "It's " in time_ans

    assert "couldn't find an exposed weather" in answer_local_ha_data(hass, "weather")
    hass.states.async_set(
        "weather.home",
        "partlycloudy",
        {"temperature": 28, "temperature_unit": "°C", "humidity": 60},
    )
    # Unexposed weather entity must never leak into local replies or session memory.
    async_expose_entity(hass, CONVERSATION_DOMAIN, "weather.home", False)
    assert "couldn't find an exposed weather" in answer_local_ha_data(hass, "weather")

    async_expose_entity(hass, CONVERSATION_DOMAIN, "weather.home", True)
    weather_ans = answer_local_ha_data(hass, "weather")
    assert "partlycloudy" in weather_ans
    assert "28°C" in weather_ans
    assert "60%" in weather_ans
