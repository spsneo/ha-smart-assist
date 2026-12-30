"""Tests for the Short-Handle Home Graph."""

from __future__ import annotations

import json

from custom_components.smart_assist.core.home_tree import (
    DeviceSpec,
    FloorSpec,
    HomeInput,
    HomeTree,
    RoomSpec,
    SensorSpec,
    is_security_device,
    normalize_kind,
)


def _sample_home() -> HomeTree:
    return HomeTree.compile(
        HomeInput(
            floors=(
                FloorSpec("ground", "Ground Floor", ("Downstairs",)),
                FloorSpec("upper", "Upper Floor", ("Upstairs",)),
            ),
            rooms=(
                RoomSpec("living_room", "Living Room", ("Hall",), "ground"),
                RoomSpec("master_bedroom", "Master Bedroom", (), "upper"),
                RoomSpec("study_room", "Study Room", ("Study",), "upper"),
            ),
            devices=(
                DeviceSpec("light.living", "Living light", "light", "living_room"),
                DeviceSpec("light.lamp", "Floor lamp", "light", "living_room"),
                DeviceSpec("fan.master", "Master fan", "fan", "master_bedroom"),
                DeviceSpec("fan.purifier", "Air purifier", "fan", "master_bedroom"),
                DeviceSpec("light.study", "Study light", "light", "study_room"),
                DeviceSpec("input_boolean.guest", "Guest mode", "input_boolean"),
                DeviceSpec("lock.front", "Front door lock", "lock", "living_room"),
                DeviceSpec("cover.garage", "Garage door", "cover", device_class="garage"),
            ),
            sensors=(
                SensorSpec(
                    "sensor.living_pm25",
                    "Living PM2.5",
                    "sensor",
                    "air_quality",
                    "living_room",
                ),
                SensorSpec(
                    "sensor.study_temp",
                    "Study temp",
                    "sensor",
                    "temperature",
                    "study_room",
                ),
            ),
        )
    )


def test_normalize_kind_and_security() -> None:
    assert normalize_kind("fan", ("Master Air Purifier",)) == "air_purifier"
    assert (
        normalize_kind("climate", ("climate.dyson_air_purifier_1", "Air Purifier Mode"))
        == "air_purifier"
    )
    assert normalize_kind("climate", ("climate.master_bedroom_ac", "AC")) == "climate"
    assert normalize_kind("fan", ("Ceiling Fan",)) == "fan"
    assert normalize_kind("input_boolean", ("Guest mode",)) == "switch"
    assert is_security_device("lock") is True
    assert is_security_device("alarm_control_panel") is True
    assert is_security_device("cover", "garage") is True
    assert (
        is_security_device("cover", None, ("cover.garage_door_opener", "Garage Door"))
        is True
    )
    assert (
        is_security_device("cover", "curtain", ("cover.smart_curtain", "Smart Curtain"))
        is False
    )


def test_compile_handles_and_fingerprint_stability() -> None:
    t1 = _sample_home()
    t2 = _sample_home()
    assert t1.fingerprint == t2.fingerprint
    assert t1.to_prompt_json() == t2.to_prompt_json()

    # Bidirectional resolution (both handle and full HA ID work).
    living = t1.resolve_room("living_room")
    assert living is not None
    assert t1.resolve_room(living.handle) == living

    purifier = t1.resolve_device("fan.purifier")
    assert purifier is not None
    assert purifier.kind == "air_purifier"
    assert t1.resolve_device(purifier.handle) == purifier

    lock = t1.resolve_device("lock.front")
    assert lock is not None and lock.security is True

    parsed = json.loads(t1.to_prompt_json())
    assert "floors" in parsed
    assert "rooms" in parsed
    assert "other_d" in parsed

    # Redundant alias matching name (case-insensitive) is omitted from prompt JSON.
    t_dup = HomeTree.compile(
        HomeInput(
            rooms=(RoomSpec("r1", "Kitchen", ("kitchen", "Rasoi")),),
            devices=(
                DeviceSpec("light.k", "Kitchen Light", "light", "r1", ("kitchen light",)),
            ),
        )
    )
    dup_json = json.loads(t_dup.to_prompt_json())
    assert dup_json["rooms"][0]["a"] == ["Rasoi"]
    assert "a" not in dup_json["rooms"][0]["d"][0]


def test_devices_and_sensors_matching() -> None:
    tree = _sample_home()
    upper_lights = tree.devices_matching(floor_ids=("upper",), kinds=("light",))
    assert [d.entity_id for d in upper_lights] == ["light.study"]

    all_lights_except_study = tree.devices_matching(
        all_home=True, kinds=("light",), exclude_room_ids=("study_room",)
    )
    assert sorted(d.entity_id for d in all_lights_except_study) == [
        "light.lamp",
        "light.living",
    ]

    # Security devices excluded by default, included on read-only queries.
    assert not any(
        d.entity_id == "lock.front" for d in tree.devices_matching(all_home=True)
    )
    assert any(
        d.entity_id == "lock.front"
        for d in tree.devices_matching(all_home=True, include_security=True)
    )

    aqi = tree.sensors_matching(metric="air_quality")
    assert [s.entity_id for s in aqi] == ["sensor.living_pm25"]
