"""Persistent voice scheduler for Smart Assist.

Runs delayed actions ("in 15 minutes"), clock-time actions ("at 7 AM"),
duration turn-offs ("for 20 minutes"), and one-shot state triggers ("when Priya
leaves") using native Home Assistant event listeners + `.storage` persistence —
never mutating the user's `automations.yaml`.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast

from homeassistant.core import (
    CALLBACK_TYPE,
    Event,
    EventStateChangedData,
    HomeAssistant,
    callback,
)
from homeassistant.helpers.event import (
    async_track_point_in_time,
    async_track_state_change_event,
)
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import DOMAIN
from .core.policy import ResolvedOp
from .core.schema import (
    ACTIONS,
    ASKED_STATES,
    MATCH_QUALITIES,
    QUERY_SHAPES,
    ActionKind,
    AskedState,
    MatchQuality,
    QueryShape,
)
from .core.session import ActiveSchedule

_LOGGER = logging.getLogger(__name__)

STORAGE_VERSION = 1
MAX_OVERDUE_FIRE = timedelta(minutes=5)
DEFAULT_STATE_TRIGGER_TTL = timedelta(hours=24)
CALLBACK_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class ScheduledTask:
    """A single persisted voice-scheduled operation."""

    id: str
    summary: str
    kind: Literal["timed", "on_state"]
    op: dict[str, Any]
    created_at: str
    fire_at: str | None = None
    trigger_entity: str | None = None
    trigger_to: str | None = None
    expires_at: str | None = None

    def to_attribute_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "summary": self.summary,
            "kind": self.kind,
            "created_at": self.created_at,
        }
        if self.fire_at:
            data["fire_at"] = self.fire_at
        if self.trigger_entity:
            data["trigger_entity"] = self.trigger_entity
        if self.trigger_to:
            data["trigger_to"] = self.trigger_to
        if self.expires_at:
            data["expires_at"] = self.expires_at
        return data


def serialize_resolved_op(op: ResolvedOp) -> dict[str, Any]:
    """Serialize a ResolvedOp (without `when`) for safe `.storage` persistence."""
    return {
        "act": op.act,
        "entity_ids": list(op.entity_ids),
        "rooms": list(op.rooms),
        "kinds": list(op.kinds),
        "all_home": op.all_home,
        "metric": op.metric,
        "pct": op.pct,
        "temp": op.temp,
        "mode": op.mode,
        "media": op.media,
        "shape": op.shape,
        "asked": op.asked,
        "match": op.match,
    }


def deserialize_resolved_op(raw: Mapping[str, Any]) -> ResolvedOp | None:
    """Reconstruct a ResolvedOp from persisted `.storage` JSON."""
    act = raw.get("act")
    if act not in ACTIONS:
        return None
    shape = raw.get("shape")
    if shape is not None and shape not in QUERY_SHAPES:
        return None
    asked = raw.get("asked")
    if asked is not None and asked not in ASKED_STATES:
        return None
    match = raw.get("match", "exact")
    if match not in MATCH_QUALITIES:
        match = "exact"

    def _tuple_str(val: Any) -> tuple[str, ...]:
        if not isinstance(val, list):
            return ()
        return tuple(v for v in val if isinstance(v, str))

    return ResolvedOp(
        act=cast(ActionKind, act),
        entity_ids=_tuple_str(raw.get("entity_ids")),
        rooms=_tuple_str(raw.get("rooms")),
        kinds=_tuple_str(raw.get("kinds")),
        all_home=bool(raw.get("all_home", False)),
        metric=raw.get("metric") if isinstance(raw.get("metric"), str) else None,
        pct=raw.get("pct")
        if isinstance(raw.get("pct"), int) and not isinstance(raw.get("pct"), bool)
        else None,
        temp=float(raw["temp"])
        if isinstance(raw.get("temp"), int | float)
        and not isinstance(raw.get("temp"), bool)
        else None,
        mode=raw.get("mode") if isinstance(raw.get("mode"), str) else None,
        media=raw.get("media") if isinstance(raw.get("media"), str) else None,
        shape=cast(QueryShape | None, shape),
        asked=cast(AskedState | None, asked),
        when=None,
        timer_id=None,
        match=cast(MatchQuality, match),
    )


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    parsed = dt_util.parse_datetime(raw)
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return dt_util.as_utc(parsed)


class VoiceScheduler:
    """Manages persistent voice-scheduled tasks and live HA event listeners."""

    def __init__(
        self,
        hass: HomeAssistant,
        entry_id: str,
        execute_callback: Callable[[ResolvedOp], Awaitable[Any]],
    ) -> None:
        self._hass = hass
        self._store: Store[dict[str, Any]] = Store(
            hass, STORAGE_VERSION, f"{DOMAIN}.{entry_id}.schedules"
        )
        self._execute_callback = execute_callback
        self._tasks: dict[str, ScheduledTask] = {}
        self._unsubs: dict[str, list[CALLBACK_TYPE]] = {}
        self._listeners: list[Callable[[], None]] = []
        self._running: set[asyncio.Task[Any]] = set()
        self._unloaded: bool = False

    def add_listener(self, cb: Callable[[], None]) -> CALLBACK_TYPE:
        """Subscribe to task-list changes (used by the active-tasks sensor)."""
        self._listeners.append(cb)

        @callback
        def _unsub() -> None:
            if cb in self._listeners:
                self._listeners.remove(cb)

        return _unsub

    def _notify_listeners(self) -> None:
        for cb in list(self._listeners):
            try:
                cb()
            except Exception:
                _LOGGER.exception("Smart Assist scheduler listener failed")

    def list_tasks(self) -> tuple[ScheduledTask, ...]:
        return tuple(self._tasks.values())

    def to_active_schedules(self) -> tuple[ActiveSchedule, ...]:
        return tuple(
            ActiveSchedule(id=t.id, summary=t.summary) for t in self._tasks.values()
        )

    async def async_load(self) -> None:
        """Restore persisted schedules after an HA restart."""
        data = await self._store.async_load()
        if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
            return

        now = dt_util.utcnow()
        changed = False
        due_now: list[ScheduledTask] = []

        for item in data["tasks"]:
            if not isinstance(item, Mapping):
                changed = True
                continue
            task = self._parse_task(item)
            if task is None:
                changed = True
                continue

            if task.kind == "timed":
                fire_dt = _parse_iso_utc(task.fire_at)
                if fire_dt is None:
                    changed = True
                    continue
                if fire_dt <= now:
                    changed = True
                    if now - fire_dt <= MAX_OVERDUE_FIRE:
                        due_now.append(task)
                    else:
                        _LOGGER.info(
                            "Pruning stale Smart Assist schedule %s (%s)",
                            task.id,
                            task.summary,
                        )
                    continue
                self._tasks[task.id] = task
                self._arm_timed(task, fire_dt)
            else:
                exp_dt = _parse_iso_utc(task.expires_at)
                if (
                    exp_dt is None
                    or exp_dt <= now
                    or not task.trigger_entity
                    or not task.trigger_to
                ):
                    changed = True
                    continue
                self._tasks[task.id] = task
                self._arm_on_state(task, exp_dt)

        if changed:
            await self._async_save()
        self._notify_listeners()

        for overdue_task in due_now:
            self._spawn_execution(overdue_task)

    def _parse_task(self, item: Mapping[str, Any]) -> ScheduledTask | None:
        tid = item.get("id")
        summary = item.get("summary")
        kind = item.get("kind")
        op = item.get("op")
        created_at = item.get("created_at")
        if (
            not isinstance(tid, str)
            or not isinstance(summary, str)
            or kind not in ("timed", "on_state")
            or not isinstance(op, dict)
            or deserialize_resolved_op(op) is None
            or not isinstance(created_at, str)
        ):
            return None
        return ScheduledTask(
            id=tid,
            summary=summary,
            kind=cast(Literal["timed", "on_state"], kind),
            op=op,
            created_at=created_at,
            fire_at=item.get("fire_at") if isinstance(item.get("fire_at"), str) else None,
            trigger_entity=item.get("trigger_entity")
            if isinstance(item.get("trigger_entity"), str)
            else None,
            trigger_to=item.get("trigger_to")
            if isinstance(item.get("trigger_to"), str)
            else None,
            expires_at=item.get("expires_at")
            if isinstance(item.get("expires_at"), str)
            else None,
        )

    async def schedule_timed(
        self,
        op: ResolvedOp,
        fire_at: datetime,
        summary: str,
    ) -> ScheduledTask:
        """Schedule a one-shot point-in-time operation."""
        fire_utc = dt_util.as_utc(fire_at)
        now = dt_util.utcnow()
        if fire_utc <= now:
            fire_utc = now + timedelta(seconds=1)

        task = ScheduledTask(
            id=self._new_id(),
            summary=summary,
            kind="timed",
            op=serialize_resolved_op(op),
            created_at=now.isoformat(),
            fire_at=fire_utc.isoformat(),
        )
        self._tasks[task.id] = task
        self._arm_timed(task, fire_utc)
        await self._async_save()
        self._notify_listeners()
        return task

    async def schedule_on_state(
        self,
        op: ResolvedOp,
        *,
        entity_id: str,
        to_state: str,
        summary: str,
        ttl: timedelta = DEFAULT_STATE_TRIGGER_TTL,
    ) -> ScheduledTask:
        """Schedule a one-shot state-triggered operation with automatic expiry."""
        now = dt_util.utcnow()
        expires_utc = now + ttl
        task = ScheduledTask(
            id=self._new_id(),
            summary=summary,
            kind="on_state",
            op=serialize_resolved_op(op),
            created_at=now.isoformat(),
            trigger_entity=entity_id,
            trigger_to=to_state,
            expires_at=expires_utc.isoformat(),
        )
        self._tasks[task.id] = task
        self._arm_on_state(task, expires_utc)
        await self._async_save()
        self._notify_listeners()
        return task

    async def cancel(
        self, timer_id: str | None = None
    ) -> tuple[list[ScheduledTask], bool]:
        """Cancel one or all active tasks.

        Returns `(cancelled_tasks, ambiguous)`. When `timer_id is None` and more
        than one schedule is active, returns `([], True)` rather than blindly
        deleting every schedule.
        """
        if not self._tasks:
            return [], False

        if timer_id is None:
            if len(self._tasks) == 1:
                only_id = next(iter(self._tasks))
                removed = self._remove_task(only_id)
                await self._async_save()
                self._notify_listeners()
                return ([removed] if removed else []), False
            return [], True

        cleaned = timer_id.strip().casefold()
        if cleaned in ("all", "*"):
            removed_all = [
                t
                for tid in list(self._tasks)
                if (t := self._remove_task(tid)) is not None
            ]
            await self._async_save()
            self._notify_listeners()
            return removed_all, False

        if timer_id in self._tasks:
            removed = self._remove_task(timer_id)
            await self._async_save()
            self._notify_listeners()
            return ([removed] if removed else []), False

        # Fallback: case-insensitive match by id or summary substring.
        matches = [
            tid
            for tid, t in self._tasks.items()
            if tid.casefold() == cleaned or cleaned in t.summary.casefold()
        ]
        if len(matches) == 1:
            removed = self._remove_task(matches[0])
            await self._async_save()
            self._notify_listeners()
            return ([removed] if removed else []), False
        if len(matches) > 1:
            return [], True
        return [], False

    def _new_id(self) -> str:
        while True:
            tid = f"t{uuid.uuid4().hex[:5]}"
            if tid not in self._tasks:
                return tid

    def _arm_timed(self, task: ScheduledTask, fire_utc: datetime) -> None:
        @callback
        def _on_fire(_now: datetime) -> None:
            popped = self._remove_task(task.id)
            if popped is None:
                return
            self._notify_listeners()
            self._spawn_save()
            self._spawn_execution(popped)

        unsub = async_track_point_in_time(self._hass, _on_fire, fire_utc)
        self._unsubs.setdefault(task.id, []).append(unsub)

    def _arm_on_state(self, task: ScheduledTask, expires_utc: datetime) -> None:
        assert task.trigger_entity is not None
        assert task.trigger_to is not None
        target_state = task.trigger_to.casefold()

        @callback
        def _on_state_change(event: Event[EventStateChangedData]) -> None:
            new_state = event.data["new_state"]
            old_state = event.data["old_state"]
            if new_state is None or new_state.state.casefold() != target_state:
                return
            if old_state is not None and old_state.state.casefold() == target_state:
                return
            # Remove before executing so rapid state flaps can never double-fire.
            popped = self._remove_task(task.id)
            if popped is None:
                return
            self._notify_listeners()
            self._spawn_save()
            self._spawn_execution(popped)

        @callback
        def _on_expire(_now: datetime) -> None:
            if self._remove_task(task.id) is not None:
                _LOGGER.info(
                    "Expired Smart Assist state-trigger schedule %s (%s)",
                    task.id,
                    task.summary,
                )
                self._notify_listeners()
                self._spawn_save()

        unsub_state = async_track_state_change_event(
            self._hass, [task.trigger_entity], _on_state_change
        )
        unsub_exp = async_track_point_in_time(self._hass, _on_expire, expires_utc)
        self._unsubs.setdefault(task.id, []).extend((unsub_state, unsub_exp))

    def _remove_task(self, task_id: str) -> ScheduledTask | None:
        for unsub in self._unsubs.pop(task_id, ()):
            try:
                unsub()
            except Exception:
                _LOGGER.debug("Ignoring error unsubscribing schedule %s", task_id)
        return self._tasks.pop(task_id, None)

    def _spawn_save(self) -> None:
        if self._unloaded:
            return
        bg = self._hass.async_create_task(self._async_save())
        self._running.add(bg)
        bg.add_done_callback(self._running.discard)

    def _spawn_execution(self, task: ScheduledTask) -> None:
        if self._unloaded:
            return

        async def _run() -> None:
            op = deserialize_resolved_op(task.op)
            if op is None:
                _LOGGER.warning("Skipping malformed scheduled task %s", task.id)
                return
            try:
                await asyncio.wait_for(
                    self._execute_callback(op),
                    timeout=CALLBACK_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                _LOGGER.warning(
                    "Smart Assist scheduled task %s (%s) timed out",
                    task.id,
                    task.summary,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                _LOGGER.exception(
                    "Smart Assist scheduled task %s (%s) failed",
                    task.id,
                    task.summary,
                )

        bg = self._hass.async_create_task(_run())
        self._running.add(bg)
        bg.add_done_callback(self._running.discard)

    async def _async_save(self) -> None:
        payload = {"tasks": [asdict(t) for t in self._tasks.values()]}
        await self._store.async_save(payload)

    async def async_unload(self) -> None:
        """Unsubscribe every listener, cancel pending bg tasks, and flush storage."""
        self._unloaded = True
        for task_id in list(self._unsubs):
            for unsub in self._unsubs.pop(task_id, ()):
                try:
                    unsub()
                except Exception:
                    _LOGGER.debug(
                        "Error unsubscribing schedule %s during unload", task_id
                    )
        for bg in list(self._running):
            bg.cancel()
        if self._running:
            await asyncio.gather(*self._running, return_exceptions=True)
            self._running.clear()
        await self._async_save()
