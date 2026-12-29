"""Tests for persistent VoiceScheduler (timers, state triggers, restart, unload)."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import async_fire_time_changed

from custom_components.smart_assist.core.policy import ResolvedOp
from custom_components.smart_assist.scheduler import VoiceScheduler, serialize_resolved_op


async def test_scheduler_timed_fire_and_listener(hass: HomeAssistant) -> None:
    fired: list[ResolvedOp] = []
    listener_hits = 0

    async def _exec(op: ResolvedOp) -> None:
        fired.append(op)

    sched = VoiceScheduler(hass, "entry1", _exec)
    unsub = sched.add_listener(lambda: _bump())

    def _bump() -> None:
        nonlocal listener_hits
        listener_hits += 1

    op = ResolvedOp(act="off", entity_ids=("light.kitchen",), kinds=("light",))
    fire_at = dt_util.utcnow() + timedelta(minutes=5)
    task = await sched.schedule_timed(op, fire_at, "Turn off Kitchen light in 5 minutes")
    assert len(sched.list_tasks()) == 1
    assert listener_hits == 1

    async_fire_time_changed(hass, fire_at + timedelta(seconds=1))
    await hass.async_block_till_done()

    assert len(fired) == 1
    assert fired[0].entity_ids == ("light.kitchen",)
    assert sched.list_tasks() == ()
    assert listener_hits == 2
    assert task.id
    unsub()
    await sched.async_unload()


async def test_scheduler_on_state_one_shot_and_expiry(hass: HomeAssistant) -> None:
    fired: list[ResolvedOp] = []

    async def _exec(op: ResolvedOp) -> None:
        fired.append(op)

    hass.states.async_set("person.priya", "home")
    sched = VoiceScheduler(hass, "entry2", _exec)
    op = ResolvedOp(act="off", entity_ids=("light.bedroom",), kinds=("light",))
    await sched.schedule_on_state(
        op,
        entity_id="person.priya",
        to_state="not_home",
        summary="Turn off Bedroom light when Priya becomes not_home",
        ttl=timedelta(hours=2),
    )
    assert len(sched.list_tasks()) == 1

    # Transition to not_home fires ONCE.
    hass.states.async_set("person.priya", "not_home")
    await hass.async_block_till_done()
    assert len(fired) == 1
    assert sched.list_tasks() == ()

    # Subsequent transitions do NOT re-fire.
    hass.states.async_set("person.priya", "home")
    hass.states.async_set("person.priya", "not_home")
    await hass.async_block_till_done()
    assert len(fired) == 1

    # State trigger that never happens auto-expires after TTL without firing.
    hass.states.async_set("person.alex", "home")
    await sched.schedule_on_state(
        op,
        entity_id="person.alex",
        to_state="not_home",
        summary="Turn off Bedroom light when Alex leaves",
        ttl=timedelta(minutes=30),
    )
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(minutes=31))
    await hass.async_block_till_done()
    assert sched.list_tasks() == ()
    assert len(fired) == 1
    await sched.async_unload()


async def test_scheduler_restart_recovery_overdue_and_stale(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
) -> None:
    now = dt_util.utcnow()
    op_dict = serialize_resolved_op(
        ResolvedOp(act="off", entity_ids=("light.hall",), kinds=("light",))
    )
    hass_storage["smart_assist.entry3.schedules"] = {
        "version": 1,
        "minor_version": 1,
        "key": "smart_assist.entry3.schedules",
        "data": {
            "tasks": [
                # 2 minutes overdue -> should fire immediately on load
                {
                    "id": "t_due",
                    "summary": "Recent overdue",
                    "kind": "timed",
                    "op": op_dict,
                    "created_at": (now - timedelta(minutes=10)).isoformat(),
                    "fire_at": (now - timedelta(minutes=2)).isoformat(),
                },
                # 20 minutes overdue -> stale, must be pruned without firing
                {
                    "id": "t_stale",
                    "summary": "Stale overdue",
                    "kind": "timed",
                    "op": op_dict,
                    "created_at": (now - timedelta(minutes=30)).isoformat(),
                    "fire_at": (now - timedelta(minutes=20)).isoformat(),
                },
                # Future task -> stays armed
                {
                    "id": "t_future",
                    "summary": "Future task",
                    "kind": "timed",
                    "op": op_dict,
                    "created_at": now.isoformat(),
                    "fire_at": (now + timedelta(minutes=15)).isoformat(),
                },
            ]
        },
    }

    fired: list[ResolvedOp] = []

    async def _exec(op: ResolvedOp) -> None:
        fired.append(op)

    sched = VoiceScheduler(hass, "entry3", _exec)
    await sched.async_load()
    await hass.async_block_till_done()

    assert len(fired) == 1  # Only t_due fired
    assert [t.id for t in sched.list_tasks()] == ["t_future"]
    await sched.async_unload()


async def test_scheduler_cancel_ambiguity_and_unload_isolation(
    hass: HomeAssistant,
) -> None:
    fired: list[ResolvedOp] = []

    async def _exec(op: ResolvedOp) -> None:
        await asyncio.sleep(0)
        fired.append(op)

    sched = VoiceScheduler(hass, "entry4", _exec)
    op = ResolvedOp(act="off", entity_ids=("light.a",), kinds=("light",))
    t1 = await sched.schedule_timed(
        op, dt_util.utcnow() + timedelta(minutes=10), "Turn off Kitchen fan"
    )
    t2 = await sched.schedule_timed(
        op, dt_util.utcnow() + timedelta(minutes=20), "Turn off Study light"
    )

    # Cancel without ID when 2 tasks exist -> ambiguous, cancels nothing!
    removed, ambiguous = await sched.cancel(None)
    assert removed == [] and ambiguous is True
    assert len(sched.list_tasks()) == 2

    # Cancel by summary substring -> cancels only matching task.
    removed, ambiguous = await sched.cancel("kitchen")
    assert [t.id for t in removed] == [t1.id]
    assert ambiguous is False

    # Now only 1 task remains -> cancel(None) cancels the sole task cleanly.
    removed, ambiguous = await sched.cancel(None)
    assert [t.id for t in removed] == [t2.id]
    assert ambiguous is False

    # Schedule one more and unload -> firing time later must NOT execute callback.
    fire_at = dt_util.utcnow() + timedelta(minutes=5)
    await sched.schedule_timed(op, fire_at, "After unload")
    await sched.async_unload()
    async_fire_time_changed(hass, fire_at + timedelta(seconds=1))
    await hass.async_block_till_done()
    assert fired == []
