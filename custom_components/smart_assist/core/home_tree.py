"""Static, cache-friendly Short-Handle Home Graph.

Compiles Assist-exposed floors, rooms, controllable devices, and read-only sensors
into a compact canonical JSON tree using tiny deterministic handles (f1, r1, d1, s1).
No live states or timestamps appear here so local KV caches and cloud prefix caches
hit on every turn.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

CONTROLLABLE_DOMAINS: frozenset[str] = frozenset(
    {
        "light",
        "fan",
        "cover",
        "climate",
        "media_player",
        "switch",
        "input_boolean",
        "vacuum",
        "scene",
        "script",
    }
)

SECURITY_DOMAINS: frozenset[str] = frozenset({"lock", "alarm_control_panel"})
ENTRANCE_COVER_CLASSES: frozenset[str] = frozenset({"door", "garage", "gate"})

KIND_LABELS: dict[str, str] = {
    "light": "lights",
    "fan": "fans",
    "air_purifier": "air purifiers",
    "cover": "curtains/blinds",
    "climate": "AC/thermostat",
    "media_player": "TV/speaker",
    "switch": "switch/plug",
    "vacuum": "vacuum",
    "scene": "scene",
    "script": "script",
}

_PURIFIER_RE = re.compile(r"purifier|air\s*clean", re.IGNORECASE)
_SECURITY_COVER_RE = re.compile(
    r"\b(?:garage(?:\s+door)?|gate|front\s+door|main\s+door|entry\s+door)\b",
    re.IGNORECASE,
)


def normalize_kind(domain: str, names: Sequence[str]) -> str:
    """Map an HA domain + entity_id/names to a human-meaningful device kind."""
    if domain in ("fan", "climate") and any(_PURIFIER_RE.search(n) for n in names):
        return "air_purifier"
    if domain == "input_boolean":
        return "switch"
    return domain


def is_security_device(
    domain: str,
    device_class: str | None = None,
    names: Sequence[str] = (),
) -> bool:
    """Whether mutating this entity is blocked by the security hard-gate."""
    if domain in SECURITY_DOMAINS:
        return True
    if domain == "cover":
        if device_class in ENTRANCE_COVER_CLASSES:
            return True
        if any(_SECURITY_COVER_RE.search(n) for n in names):
            return True
    return False


@dataclass(frozen=True, slots=True)
class FloorSpec:
    id: str
    name: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RoomSpec:
    id: str
    name: str
    aliases: tuple[str, ...] = ()
    floor_id: str | None = None


@dataclass(frozen=True, slots=True)
class DeviceSpec:
    entity_id: str
    name: str
    domain: str
    room_id: str | None = None
    aliases: tuple[str, ...] = ()
    device_class: str | None = None


@dataclass(frozen=True, slots=True)
class SensorSpec:
    entity_id: str
    name: str
    domain: str  # sensor, binary_sensor, lock, person, weather
    metric: str  # air_quality, temperature, humidity, energy, openings, presence, weather
    room_id: str | None = None
    aliases: tuple[str, ...] = ()
    device_class: str | None = None


@dataclass(frozen=True, slots=True)
class HomeInput:
    rooms: tuple[RoomSpec, ...] = ()
    devices: tuple[DeviceSpec, ...] = ()
    sensors: tuple[SensorSpec, ...] = ()
    floors: tuple[FloorSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class CompiledFloor:
    handle: str
    id: str
    name: str
    aliases: tuple[str, ...] = ()

    @property
    def all_names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


@dataclass(frozen=True, slots=True)
class CompiledRoom:
    handle: str
    id: str
    name: str
    aliases: tuple[str, ...] = ()
    floor_handle: str | None = None
    floor_id: str | None = None

    @property
    def all_names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


@dataclass(frozen=True, slots=True)
class CompiledDevice:
    handle: str
    entity_id: str
    name: str
    domain: str
    kind: str
    room_handle: str | None = None
    room_id: str | None = None
    aliases: tuple[str, ...] = ()
    device_class: str | None = None
    security: bool = False

    @property
    def all_names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


@dataclass(frozen=True, slots=True)
class CompiledSensor:
    handle: str
    entity_id: str
    name: str
    domain: str
    metric: str
    room_handle: str | None = None
    room_id: str | None = None
    aliases: tuple[str, ...] = ()
    device_class: str | None = None

    @property
    def all_names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


@dataclass(slots=True)
class HomeTree:
    """Compiled static Home Graph with bidirectional handle <-> HA ID maps."""

    floors: tuple[CompiledFloor, ...]
    rooms: tuple[CompiledRoom, ...]
    devices: tuple[CompiledDevice, ...]
    sensors: tuple[CompiledSensor, ...]
    fingerprint: str
    _prompt_json: str = field(repr=False)
    _floor_by_key: dict[str, CompiledFloor] = field(repr=False)
    _room_by_key: dict[str, CompiledRoom] = field(repr=False)
    _device_by_key: dict[str, CompiledDevice] = field(repr=False)
    _sensor_by_key: dict[str, CompiledSensor] = field(repr=False)

    @classmethod
    def compile(cls, raw: HomeInput) -> HomeTree:
        """Compile raw HomeInput into deterministic short handles and prompt JSON."""
        floor_by_key: dict[str, CompiledFloor] = {}
        compiled_floors: list[CompiledFloor] = []
        for idx, fl in enumerate(sorted(raw.floors, key=lambda x: x.id), start=1):
            cf = CompiledFloor(
                handle=f"f{idx}",
                id=fl.id,
                name=fl.name,
                aliases=fl.aliases,
            )
            compiled_floors.append(cf)
            floor_by_key[cf.handle] = cf
            floor_by_key[cf.id] = cf

        room_by_key: dict[str, CompiledRoom] = {}
        compiled_rooms: list[CompiledRoom] = []
        for idx, rm in enumerate(sorted(raw.rooms, key=lambda x: x.id), start=1):
            fl_obj = floor_by_key.get(rm.floor_id) if rm.floor_id else None
            cr = CompiledRoom(
                handle=f"r{idx}",
                id=rm.id,
                name=rm.name,
                aliases=rm.aliases,
                floor_handle=fl_obj.handle if fl_obj else None,
                floor_id=fl_obj.id if fl_obj else None,
            )
            compiled_rooms.append(cr)
            room_by_key[cr.handle] = cr
            room_by_key[cr.id] = cr

        device_by_key: dict[str, CompiledDevice] = {}
        compiled_devices: list[CompiledDevice] = []
        for idx, dev in enumerate(
            sorted(raw.devices, key=lambda x: x.entity_id), start=1
        ):
            rm_obj = room_by_key.get(dev.room_id) if dev.room_id else None
            kind = normalize_kind(dev.domain, (dev.entity_id, dev.name, *dev.aliases))
            cd = CompiledDevice(
                handle=f"d{idx}",
                entity_id=dev.entity_id,
                name=dev.name,
                domain=dev.domain,
                kind=kind,
                room_handle=rm_obj.handle if rm_obj else None,
                room_id=rm_obj.id if rm_obj else None,
                aliases=dev.aliases,
                device_class=dev.device_class,
                security=is_security_device(
                    dev.domain,
                    dev.device_class,
                    (dev.entity_id, dev.name, *dev.aliases),
                ),
            )
            compiled_devices.append(cd)
            device_by_key[cd.handle] = cd
            device_by_key[cd.entity_id] = cd

        sensor_by_key: dict[str, CompiledSensor] = {}
        compiled_sensors: list[CompiledSensor] = []
        for idx, sen in enumerate(
            sorted(raw.sensors, key=lambda x: x.entity_id), start=1
        ):
            rm_obj = room_by_key.get(sen.room_id) if sen.room_id else None
            cs = CompiledSensor(
                handle=f"s{idx}",
                entity_id=sen.entity_id,
                name=sen.name,
                domain=sen.domain,
                metric=sen.metric,
                room_handle=rm_obj.handle if rm_obj else None,
                room_id=rm_obj.id if rm_obj else None,
                aliases=sen.aliases,
                device_class=sen.device_class,
            )
            compiled_sensors.append(cs)
            sensor_by_key[cs.handle] = cs
            sensor_by_key[cs.entity_id] = cs

        payload = _build_prompt_payload(
            compiled_floors, compiled_rooms, compiled_devices, compiled_sensors
        )
        prompt_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        fingerprint = hashlib.sha256(prompt_json.encode("utf-8")).hexdigest()[:12]

        return cls(
            floors=tuple(compiled_floors),
            rooms=tuple(compiled_rooms),
            devices=tuple(compiled_devices),
            sensors=tuple(compiled_sensors),
            fingerprint=fingerprint,
            _prompt_json=prompt_json,
            _floor_by_key=floor_by_key,
            _room_by_key=room_by_key,
            _device_by_key=device_by_key,
            _sensor_by_key=sensor_by_key,
        )

    def to_prompt_json(self) -> str:
        """Compact, deterministic JSON for the static prompt prefix."""
        return self._prompt_json

    def resolve_floor(self, key: str) -> CompiledFloor | None:
        return self._floor_by_key.get(key)

    def resolve_room(self, key: str) -> CompiledRoom | None:
        return self._room_by_key.get(key)

    def resolve_device(self, key: str) -> CompiledDevice | None:
        return self._device_by_key.get(key)

    def resolve_sensor(self, key: str) -> CompiledSensor | None:
        return self._sensor_by_key.get(key)

    def resolve_any_entity(self, key: str) -> CompiledDevice | CompiledSensor | None:
        return self._device_by_key.get(key) or self._sensor_by_key.get(key)

    def rooms_on_floor(self, floor_id: str) -> tuple[CompiledRoom, ...]:
        return tuple(r for r in self.rooms if r.floor_id == floor_id)

    def devices_matching(
        self,
        *,
        room_ids: Sequence[str] = (),
        floor_ids: Sequence[str] = (),
        kinds: Sequence[str] = (),
        all_home: bool = False,
        exclude_room_ids: Sequence[str] = (),
        exclude_entity_ids: Sequence[str] = (),
        include_security: bool = False,
    ) -> list[CompiledDevice]:
        """Resolve a scope filter to concrete exposed devices."""
        allowed_rooms: set[str] | None = None
        if not all_home:
            scoped: set[str] = set(room_ids)
            for fid in floor_ids:
                scoped.update(r.id for r in self.rooms_on_floor(fid))
            allowed_rooms = scoped

        excl_rooms = set(exclude_room_ids)
        excl_ids = set(exclude_entity_ids)
        kind_set = set(kinds)

        matched: list[CompiledDevice] = []
        for dev in self.devices:
            if dev.security and not include_security:
                continue
            if dev.entity_id in excl_ids:
                continue
            if dev.room_id and dev.room_id in excl_rooms:
                continue
            if allowed_rooms is not None and dev.room_id not in allowed_rooms:
                continue
            if kind_set and dev.kind not in kind_set:
                continue
            matched.append(dev)
        return matched

    def sensors_matching(
        self,
        *,
        metric: str | None = None,
        room_ids: Sequence[str] = (),
        floor_ids: Sequence[str] = (),
        all_home: bool = False,
    ) -> list[CompiledSensor]:
        """Resolve read-only sensors by metric and optional room/floor scope."""
        allowed_rooms: set[str] | None = None
        if not all_home and (room_ids or floor_ids):
            scoped: set[str] = set(room_ids)
            for fid in floor_ids:
                scoped.update(r.id for r in self.rooms_on_floor(fid))
            allowed_rooms = scoped

        matched: list[CompiledSensor] = []
        for sen in self.sensors:
            if metric and sen.metric != metric:
                continue
            if allowed_rooms is not None and sen.room_id not in allowed_rooms:
                continue
            matched.append(sen)
        return matched


def _dedup_aliases(name: str, aliases: Sequence[str]) -> list[str]:
    norm_name = name.casefold()
    seen: set[str] = {norm_name}
    out: list[str] = []
    for a in aliases:
        key = a.casefold()
        if key not in seen:
            seen.add(key)
            out.append(a)
    return out


def _device_entry(dev: CompiledDevice) -> dict[str, Any]:
    entry: dict[str, Any] = {"h": dev.handle, "n": dev.name, "k": dev.kind}
    if aliases := _dedup_aliases(dev.name, dev.aliases):
        entry["a"] = aliases
    if dev.security:
        entry["sec"] = True
    return entry


def _sensor_entry(sen: CompiledSensor) -> dict[str, Any]:
    entry: dict[str, Any] = {"h": sen.handle, "n": sen.name, "m": sen.metric}
    if aliases := _dedup_aliases(sen.name, sen.aliases):
        entry["a"] = aliases
    return entry


def _build_prompt_payload(
    floors: Sequence[CompiledFloor],
    rooms: Sequence[CompiledRoom],
    devices: Sequence[CompiledDevice],
    sensors: Sequence[CompiledSensor],
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if floors:
        payload["floors"] = [
            {
                "h": fl.handle,
                "n": fl.name,
                **(
                    {"a": fl_aliases}
                    if (fl_aliases := _dedup_aliases(fl.name, fl.aliases))
                    else {}
                ),
            }
            for fl in floors
        ]

    rooms_list: list[dict[str, Any]] = []
    for rm in rooms:
        r_devs = [_device_entry(d) for d in devices if d.room_id == rm.id]
        r_sens = [_sensor_entry(s) for s in sensors if s.room_id == rm.id]
        entry: dict[str, Any] = {"h": rm.handle, "n": rm.name}
        if rm_aliases := _dedup_aliases(rm.name, rm.aliases):
            entry["a"] = rm_aliases
        if rm.floor_handle:
            entry["f"] = rm.floor_handle
        if r_devs:
            entry["d"] = r_devs
        if r_sens:
            entry["s"] = r_sens
        rooms_list.append(entry)
    payload["rooms"] = rooms_list

    unassigned_d = [_device_entry(d) for d in devices if d.room_id is None]
    unassigned_s = [_sensor_entry(s) for s in sensors if s.room_id is None]
    if unassigned_d:
        payload["other_d"] = unassigned_d
    if unassigned_s:
        payload["other_s"] = unassigned_s
    return payload


_GENERIC_STT_WORDS: frozenset[str] = frozenset(
    {
        "ac",
        "air conditioner",
        "blind",
        "blinds",
        "bulb",
        "climate",
        "cover",
        "curtain",
        "curtains",
        "fan",
        "fans",
        "heater",
        "lamp",
        "lamps",
        "light",
        "lights",
        "lock",
        "media",
        "outlet",
        "plug",
        "purifier",
        "scene",
        "script",
        "sensor",
        "shade",
        "shades",
        "speaker",
        "switch",
        "switches",
        "thermostat",
        "tv",
        "vacuum",
    }
)


def build_home_vocabulary(
    tree: HomeTree,
    *,
    max_terms: int = 100,
    max_term_len: int = 64,
) -> tuple[str, ...]:
    """Build a prioritized, deduplicated STT custom vocabulary from a HomeTree.

    Priority order:
      1. Floors and floor aliases
      2. Rooms and room aliases (highest-value proper nouns like 'Mandir')
      3. Distinctive device names, aliases, and room-stripped suffixes
      4. Distinctive sensor names and aliases (if slots remain)
    """
    if max_terms <= 0:
        return ()

    seen: set[str] = set()
    terms: list[str] = []

    def _add(raw: str, *, skip_generic: bool = False) -> None:
        if len(terms) >= max_terms:
            return
        cleaned = " ".join(raw.split()).strip()
        if len(cleaned) < 2 or len(cleaned) > max_term_len:
            return
        key = cleaned.casefold()
        if skip_generic and key in _GENERIC_STT_WORDS:
            return
        if key in seen:
            return
        seen.add(key)
        terms.append(cleaned)

    for fl in tree.floors:
        for name in fl.all_names:
            _add(name)

    room_names_by_id: dict[str, str] = {}
    for rm in tree.rooms:
        room_names_by_id[rm.id] = rm.name
        for name in rm.all_names:
            _add(name)

    for dev in tree.devices:
        room_prefix = (
            f"{room_names_by_id[dev.room_id].casefold()} "
            if dev.room_id and dev.room_id in room_names_by_id
            else ""
        )
        for name in dev.all_names:
            candidate = name
            if room_prefix and name.casefold().startswith(room_prefix):
                candidate = name[len(room_prefix) :].strip()
            if candidate:
                _add(candidate, skip_generic=True)

    for sen in tree.sensors:
        room_prefix = (
            f"{room_names_by_id[sen.room_id].casefold()} "
            if sen.room_id and sen.room_id in room_names_by_id
            else ""
        )
        for name in sen.all_names:
            candidate = name
            if room_prefix and name.casefold().startswith(room_prefix):
                candidate = name[len(room_prefix) :].strip()
            if candidate:
                _add(candidate, skip_generic=True)

    return tuple(terms)
