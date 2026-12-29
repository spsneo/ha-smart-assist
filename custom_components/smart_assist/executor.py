"""Parallel, bounded-timeout Home Assistant executor for Smart Assist.

Executes verified ResolvedOps against Home Assistant services and live states,
producing a factual ExecutionReceipt. Every HA service call runs with an
explicit timeout inside `asyncio.gather(..., return_exceptions=True)` so one
offline or slow device can never hang the pipeline or block other devices.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Literal

from homeassistant.core import Context, HomeAssistant, State
from homeassistant.util import dt as dt_util

from .const import DEFAULT_SERVICE_TIMEOUT
from .core.home_tree import HomeTree
from .core.policy import Decision, ResolvedOp
from .core.schema import ActionKind
from .scheduler import ScheduledTask, VoiceScheduler

type OutcomeStatus = Literal["ok", "already", "unreachable", "failed"]

_UNAVAILABLE_STATES: frozenset[str] = frozenset({"unavailable", "unknown"})

_MEDIA_SERVICE_MAP: dict[str, str] = {
    "play": "media_play",
    "pause": "media_pause",
    "stop": "media_stop",
    "next": "media_next_track",
    "prev": "media_previous_track",
    "vol_up": "volume_up",
    "vol_down": "volume_down",
    "vol_set": "volume_set",
    "mute": "volume_mute",
}


@dataclass(frozen=True, slots=True)
class EntityOutcome:
    entity_id: str
    name: str
    room_id: str | None
    room_name: str | None
    kind: str
    act: ActionKind
    status: OutcomeStatus
    detail: str | None = None
    op_index: int = 0


@dataclass(frozen=True, slots=True)
class StateReading:
    entity_id: str
    name: str
    room_id: str | None
    room_name: str | None
    kind: str
    metric: str | None
    state: str
    unit: str | None = None
    position: int | None = None
    temperature: float | None = None
    brightness_pct: int | None = None
    unavailable: bool = False


@dataclass(frozen=True, slots=True)
class ExecutionReceipt:
    """Factual record of everything Smart Assist did or read on a turn."""

    ops: tuple[ResolvedOp, ...]
    outcomes: tuple[EntityOutcome, ...] = ()
    readings: tuple[StateReading, ...] = ()
    scheduled: tuple[ScheduledTask, ...] = ()
    cancelled_schedules: tuple[ScheduledTask, ...] = ()
    active_schedules: tuple[ScheduledTask, ...] = ()
    cancel_ambiguous: bool = False
    schedules_disabled: bool = False
    skipped_unknown: tuple[str, ...] = ()
    phonetic_notes: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def _entity_meta(
    entity_id: str, tree: HomeTree, state: State | None
) -> tuple[str, str | None, str | None, str, str | None]:
    """Return (name, room_id, room_name, kind, metric)."""
    if (dev := tree.resolve_device(entity_id)) is not None:
        rm = tree.resolve_room(dev.room_id) if dev.room_id else None
        return dev.name, dev.room_id, rm.name if rm else None, dev.kind, None
    if (sen := tree.resolve_sensor(entity_id)) is not None:
        rm = tree.resolve_room(sen.room_id) if sen.room_id else None
        return sen.name, sen.room_id, rm.name if rm else None, sen.domain, sen.metric
    raw_name = state.name if state is not None else entity_id
    name = " ".join(raw_name.split()) or entity_id
    domain = entity_id.split(".", 1)[0]
    return name, None, None, domain, None


def _is_already_in_state(op: ResolvedOp, state: State) -> bool:
    """Return True if the entity is already at the requested state/level."""
    domain = state.domain
    cur = state.state

    if domain in ("scene", "script"):
        return False

    if op.act == "on":
        if domain == "cover":
            return cur == "open"
        if domain == "vacuum":
            return cur == "cleaning"
        if domain == "climate":
            return cur not in ("off", "unavailable", "unknown")
        return cur == "on"

    if op.act == "off":
        if domain == "cover":
            return cur == "closed"
        if domain == "vacuum":
            return cur in ("docked", "returning", "idle")
        return cur == "off"

    if op.act == "brightness" and op.pct is not None:
        if op.pct == 0:
            return cur == "off"
        if cur == "on" and isinstance(
            raw_b := state.attributes.get("brightness"), int | float
        ):
            cur_pct = round(raw_b * 100 / 255)
            return abs(cur_pct - op.pct) <= 2
        return False

    if op.act == "position" and op.pct is not None:
        if isinstance(raw_p := state.attributes.get("current_position"), int | float):
            return abs(round(raw_p) - op.pct) <= 2
        return False

    if op.act == "fan_speed" and op.pct is not None:
        if op.pct == 0:
            return cur == "off"
        if cur == "on" and isinstance(
            raw_p := state.attributes.get("percentage"), int | float
        ):
            return abs(round(raw_p) - op.pct) <= 2
        return False

    return False


def _service_call_for(
    op: ResolvedOp, entity_id: str, state: State
) -> tuple[str, str, dict[str, Any]] | None:
    """Map (ResolvedOp, entity_id, current_state) to (domain, service, data)."""
    domain = state.domain
    base: dict[str, Any] = {"entity_id": entity_id}

    if op.act == "on":
        if domain == "cover":
            return "cover", "open_cover", base
        if domain == "scene":
            return "scene", "turn_on", base
        if domain == "script":
            return "script", "turn_on", base
        if domain == "vacuum":
            return "vacuum", "start", base
        if domain == "climate":
            return "climate", "turn_on", base
        if domain == "media_player":
            return "media_player", "turn_on", base
        return "homeassistant", "turn_on", base

    if op.act == "off":
        if domain == "cover":
            return "cover", "close_cover", base
        if domain == "vacuum":
            return "vacuum", "return_to_base", base
        if domain == "climate":
            return "climate", "turn_off", base
        if domain == "media_player":
            return "media_player", "turn_off", base
        return "homeassistant", "turn_off", base

    if op.act == "toggle":
        if domain == "cover":
            return "cover", "toggle", base
        return "homeassistant", "toggle", base

    if op.act == "brightness" and op.pct is not None:
        if op.pct == 0:
            return "light", "turn_off", base
        return "light", "turn_on", {**base, "brightness_pct": op.pct}

    if op.act == "position" and op.pct is not None:
        if op.pct == 0:
            return "cover", "close_cover", base
        return "cover", "set_cover_position", {**base, "position": op.pct}

    if op.act == "fan_speed" and op.pct is not None:
        if op.pct == 0:
            return "fan", "turn_off", base
        return "fan", "set_percentage", {**base, "percentage": op.pct}

    if op.act == "climate":
        if op.mode == "off":
            return "climate", "turn_off", base
        if op.temp is not None and op.mode is not None:
            return (
                "climate",
                "set_temperature",
                {**base, "temperature": op.temp, "hvac_mode": op.mode},
            )
        if op.temp is not None:
            return "climate", "set_temperature", {**base, "temperature": op.temp}
        if op.mode is not None:
            return "climate", "set_hvac_mode", {**base, "hvac_mode": op.mode}
        return None

    if op.act == "media" and op.media is not None:
        svc = _MEDIA_SERVICE_MAP.get(op.media)
        if svc is None:
            return None
        if op.media == "mute":
            muted = bool(state.attributes.get("is_volume_muted", False))
            return "media_player", svc, {**base, "is_volume_muted": not muted}
        if op.media == "vol_set" and op.pct is not None:
            level = round(max(0, min(100, op.pct)) / 100.0, 2)
            return "media_player", svc, {**base, "volume_level": level}
        return "media_player", svc, base

    return None


def _inverse_action(act: ActionKind) -> ActionKind:
    if act == "off":
        return "on"
    return "off"


def _format_duration(seconds: int) -> str:
    if seconds >= 3600 and seconds % 3600 == 0:
        hrs = seconds // 3600
        return f"{hrs} hour" if hrs == 1 else f"{hrs} hours"
    if seconds >= 60 and seconds % 60 == 0:
        mins = seconds // 60
        return f"{mins} minute" if mins == 1 else f"{mins} minutes"
    if seconds >= 60:
        mins, rem = divmod(seconds, 60)
        return f"{mins} min {rem} sec"
    return f"{seconds} second" if seconds == 1 else f"{seconds} seconds"


def _describe_op_target(op: ResolvedOp, tree: HomeTree) -> str:
    if op.all_home:
        kind = op.kinds[0].replace("_", " ") + "s" if len(op.kinds) == 1 else "devices"
        return f"all {kind}"
    if len(op.entity_ids) == 1:
        if dev := tree.resolve_device(op.entity_ids[0]):
            return dev.name
        return op.entity_ids[0]
    if len(op.rooms) == 1 and len(op.kinds) == 1:
        rm = tree.resolve_room(op.rooms[0])
        rm_name = rm.name if rm else op.rooms[0]
        kind_label = op.kinds[0].replace("_", " ")
        return f"{rm_name} {kind_label}s"
    return f"{len(op.entity_ids)} devices"


def _describe_action_phrase(op: ResolvedOp, tree: HomeTree) -> str:
    target = _describe_op_target(op, tree)
    if op.act == "on":
        return f"Turn on {target}"
    if op.act == "off":
        return f"Turn off {target}"
    if op.act == "toggle":
        return f"Toggle {target}"
    if op.act == "brightness" and op.pct is not None:
        return f"Set {target} to {op.pct}%"
    if op.act == "position" and op.pct is not None:
        return f"Set {target} to {op.pct}%"
    if op.act == "fan_speed" and op.pct is not None:
        return f"Set {target} to {op.pct}%"
    if op.act == "climate":
        if op.temp is not None:
            return f"Set {target} to {op.temp:g} degrees"
        if op.mode:
            return f"Set {target} to {op.mode}"
    return f"Update {target}"


def _next_local_time(hhmm: str) -> datetime:
    """Resolve HH:MM to the next upcoming local datetime (today or tomorrow)."""
    hour_s, min_s = hhmm.split(":", 1)
    now_local = dt_util.now()
    target = now_local.replace(
        hour=int(hour_s), minute=int(min_s), second=0, microsecond=0
    )
    if target <= now_local:
        target += timedelta(days=1)
    return target


class Executor:
    """Executes verified Smart Assist decisions against Home Assistant."""

    def __init__(
        self,
        hass: HomeAssistant,
        scheduler: VoiceScheduler | None = None,
        *,
        service_timeout_s: float = DEFAULT_SERVICE_TIMEOUT,
        schedules_enabled: bool = True,
    ) -> None:
        self._hass = hass
        self._scheduler = scheduler
        self._service_timeout_s = max(1.0, float(service_timeout_s))
        self._schedules_enabled = schedules_enabled

    async def async_execute_decision(
        self,
        decision: Decision,
        tree: HomeTree,
        *,
        context: Context | None = None,
    ) -> ExecutionReceipt:
        """Execute all verified operations in a Decision and return a receipt."""
        outcomes: list[EntityOutcome] = []
        readings: list[StateReading] = []
        scheduled: list[ScheduledTask] = []
        cancelled: list[ScheduledTask] = []
        active: list[ScheduledTask] = []
        errors: list[str] = []
        cancel_ambiguous = False
        schedules_disabled = False

        for idx, op in enumerate(decision.ops):
            if op.act == "list_timers":
                if self._scheduler is not None:
                    active.extend(self._scheduler.list_tasks())
                continue

            if op.act == "cancel_timer":
                if self._scheduler is not None:
                    removed, ambiguous = await self._scheduler.cancel(op.timer_id)
                    cancelled.extend(removed)
                    cancel_ambiguous = cancel_ambiguous or ambiguous
                    if ambiguous:
                        active.extend(self._scheduler.list_tasks())
                continue

            if op.act in ("state", "sensors"):
                readings.extend(self._read_entities(op, tree))
                continue

            if op.when is not None:
                if not self._schedules_enabled or self._scheduler is None:
                    schedules_disabled = True
                    continue
                op_outcomes, op_sched, op_err = await self._handle_scheduled_op(
                    op, tree, context=context, op_index=idx
                )
                outcomes.extend(op_outcomes)
                if op_sched is not None:
                    scheduled.append(op_sched)
                if op_err:
                    errors.append(op_err)
                continue

            op_outcomes = await self.async_execute_op(
                op, tree, context=context, op_index=idx
            )
            outcomes.extend(op_outcomes)

        return ExecutionReceipt(
            ops=decision.ops,
            outcomes=tuple(outcomes),
            readings=tuple(readings),
            scheduled=tuple(scheduled),
            cancelled_schedules=tuple(cancelled),
            active_schedules=tuple(active),
            cancel_ambiguous=cancel_ambiguous,
            schedules_disabled=schedules_disabled,
            skipped_unknown=decision.skipped_unknown,
            phonetic_notes=decision.phonetic_notes,
            errors=tuple(errors),
        )

    async def async_execute_op(
        self,
        op: ResolvedOp,
        tree: HomeTree | None = None,
        *,
        context: Context | None = None,
        op_index: int = 0,
    ) -> list[EntityOutcome]:
        """Execute a single immediate ResolvedOp in parallel with per-call timeouts."""
        if not op.entity_ids:
            return []

        async def _one(entity_id: str) -> EntityOutcome:
            state = self._hass.states.get(entity_id)
            if tree is not None:
                name, room_id, room_name, kind, _ = _entity_meta(entity_id, tree, state)
            else:
                raw_name = state.name if state is not None else entity_id
                name = " ".join(raw_name.split()) or entity_id
                room_id, room_name, kind = None, None, entity_id.split(".", 1)[0]

            if state is None or state.state in _UNAVAILABLE_STATES:
                return EntityOutcome(
                    entity_id=entity_id,
                    name=name,
                    room_id=room_id,
                    room_name=room_name,
                    kind=kind,
                    act=op.act,
                    status="unreachable",
                    detail="unavailable",
                    op_index=op_index,
                )

            if _is_already_in_state(op, state):
                return EntityOutcome(
                    entity_id=entity_id,
                    name=name,
                    room_id=room_id,
                    room_name=room_name,
                    kind=kind,
                    act=op.act,
                    status="already",
                    op_index=op_index,
                )

            svc_spec = _service_call_for(op, entity_id, state)
            if svc_spec is None:
                return EntityOutcome(
                    entity_id=entity_id,
                    name=name,
                    room_id=room_id,
                    room_name=room_name,
                    kind=kind,
                    act=op.act,
                    status="failed",
                    detail="unsupported action",
                    op_index=op_index,
                )

            domain, service, data = svc_spec
            try:
                await asyncio.wait_for(
                    self._hass.services.async_call(
                        domain,
                        service,
                        data,
                        blocking=True,
                        context=context,
                    ),
                    timeout=self._service_timeout_s,
                )
            except TimeoutError:
                return EntityOutcome(
                    entity_id=entity_id,
                    name=name,
                    room_id=room_id,
                    room_name=room_name,
                    kind=kind,
                    act=op.act,
                    status="failed",
                    detail="timed out",
                    op_index=op_index,
                )
            except Exception as err:
                return EntityOutcome(
                    entity_id=entity_id,
                    name=name,
                    room_id=room_id,
                    room_name=room_name,
                    kind=kind,
                    act=op.act,
                    status="failed",
                    detail=str(err),
                    op_index=op_index,
                )

            return EntityOutcome(
                entity_id=entity_id,
                name=name,
                room_id=room_id,
                room_name=room_name,
                kind=kind,
                act=op.act,
                status="ok",
                op_index=op_index,
            )

        results = await asyncio.gather(
            *(_one(eid) for eid in op.entity_ids),
            return_exceptions=True,
        )
        outcomes: list[EntityOutcome] = []
        for eid, res in zip(op.entity_ids, results, strict=True):
            if isinstance(res, BaseException):
                outcomes.append(
                    EntityOutcome(
                        entity_id=eid,
                        name=eid,
                        room_id=None,
                        room_name=None,
                        kind=eid.split(".", 1)[0],
                        act=op.act,
                        status="failed",
                        detail=str(res),
                        op_index=op_index,
                    )
                )
            else:
                outcomes.append(res)
        return outcomes

    async def _handle_scheduled_op(
        self,
        op: ResolvedOp,
        tree: HomeTree,
        *,
        context: Context | None = None,
        op_index: int = 0,
    ) -> tuple[list[EntityOutcome], ScheduledTask | None, str | None]:
        assert op.when is not None
        assert self._scheduler is not None
        when = op.when
        immediate_op = replace(op, when=None)

        if when.kind == "delay" and when.sec is not None:
            fire_at = dt_util.utcnow() + timedelta(seconds=when.sec)
            phrase = _describe_action_phrase(immediate_op, tree)
            summary = f"{phrase} in {_format_duration(when.sec)}"
            task = await self._scheduler.schedule_timed(immediate_op, fire_at, summary)
            return [], task, None

        if when.kind == "at" and when.at is not None:
            fire_local = _next_local_time(when.at)
            hour = fire_local.strftime("%I").lstrip("0") or "12"
            time_label = f"{hour}:{fire_local.strftime('%M')} {fire_local.strftime('%p')}"
            summary = f"{_describe_action_phrase(immediate_op, tree)} at {time_label}"
            task = await self._scheduler.schedule_timed(immediate_op, fire_local, summary)
            return [], task, None

        if when.kind == "duration" and when.sec is not None:
            # Execute the primary op now; schedule the inverse only for reachable targets.
            outcomes = await self.async_execute_op(
                immediate_op, tree, context=context, op_index=op_index
            )
            active_eids = tuple(
                o.entity_id for o in outcomes if o.status in ("ok", "already")
            )
            if not active_eids:
                return outcomes, None, None
            inverse_op = ResolvedOp(
                act=_inverse_action(immediate_op.act),
                entity_ids=active_eids,
                rooms=immediate_op.rooms,
                kinds=immediate_op.kinds,
                all_home=immediate_op.all_home,
                match=immediate_op.match,
            )
            fire_at = dt_util.utcnow() + timedelta(seconds=when.sec)
            phrase = _describe_action_phrase(inverse_op, tree)
            summary = f"{phrase} in {_format_duration(when.sec)}"
            task = await self._scheduler.schedule_timed(inverse_op, fire_at, summary)
            return outcomes, task, None

        if when.kind == "on_state" and when.entity and when.to:
            ent = tree.resolve_any_entity(when.entity)
            trig_name = ent.name if ent else when.entity
            phrase = _describe_action_phrase(immediate_op, tree)
            summary = f"{phrase} when {trig_name} becomes {when.to}"
            task = await self._scheduler.schedule_on_state(
                immediate_op,
                entity_id=when.entity,
                to_state=when.to,
                summary=summary,
            )
            return [], task, None

        return [], None, "Unsupported schedule configuration"

    def _read_entities(self, op: ResolvedOp, tree: HomeTree) -> list[StateReading]:
        readings: list[StateReading] = []
        for entity_id in op.entity_ids:
            state = self._hass.states.get(entity_id)
            name, room_id, room_name, kind, metric = _entity_meta(entity_id, tree, state)
            if state is None or state.state in _UNAVAILABLE_STATES:
                readings.append(
                    StateReading(
                        entity_id=entity_id,
                        name=name,
                        room_id=room_id,
                        room_name=room_name,
                        kind=kind,
                        metric=metric or op.metric,
                        state="unavailable",
                        unavailable=True,
                    )
                )
                continue

            attrs = state.attributes
            unit = attrs.get("unit_of_measurement")
            raw_pos = attrs.get("current_position")
            raw_temp = attrs.get("current_temperature") or attrs.get("temperature")
            raw_b = attrs.get("brightness")

            readings.append(
                StateReading(
                    entity_id=entity_id,
                    name=name,
                    room_id=room_id,
                    room_name=room_name,
                    kind=kind,
                    metric=metric or op.metric,
                    state=state.state,
                    unit=unit if isinstance(unit, str) else None,
                    position=round(raw_pos) if isinstance(raw_pos, int | float) else None,
                    temperature=float(raw_temp)
                    if isinstance(raw_temp, int | float)
                    else None,
                    brightness_pct=round(raw_b * 100 / 255)
                    if isinstance(raw_b, int | float)
                    else None,
                    unavailable=False,
                )
            )
        return readings
