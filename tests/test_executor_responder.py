"""Tests for parallel Executor and deterministic/Tier-2 Responder."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

from homeassistant.core import HomeAssistant, ServiceCall

from custom_components.smart_assist.core.home_tree import (
    DeviceSpec,
    HomeInput,
    HomeTree,
    RoomSpec,
    SensorSpec,
)
from custom_components.smart_assist.core.policy import Decision, ResolvedOp
from custom_components.smart_assist.core.schema import PlanUsage, WhenSpec
from custom_components.smart_assist.executor import Executor
from custom_components.smart_assist.providers import ProviderUnavailableError, QaReply
from custom_components.smart_assist.responder import (
    async_respond_cloud_qa,
    async_respond_receipt,
)
from custom_components.smart_assist.scheduler import VoiceScheduler


def _sample_tree() -> HomeTree:
    return HomeTree.compile(
        HomeInput(
            rooms=(
                RoomSpec("living", "Living Room"),
                RoomSpec("bedroom", "Bedroom"),
            ),
            devices=(
                DeviceSpec("light.living_1", "Living Ceiling", "light", "living"),
                DeviceSpec("light.living_2", "Living Lamp", "light", "living"),
                DeviceSpec("light.bedroom", "Bedroom Light", "light", "bedroom"),
                DeviceSpec("cover.curtains", "Living Curtains", "cover", "living"),
                DeviceSpec("switch.geyser", "Geyser", "switch", "bedroom"),
                DeviceSpec("media_player.tv", "Living TV", "media_player", "living"),
            ),
            sensors=(
                SensorSpec(
                    "sensor.living_pm25",
                    "Living PM2.5",
                    "sensor",
                    "air_quality",
                    "living",
                ),
            ),
        )
    )


async def test_executor_parallel_timeout_isolation_and_preflight(
    hass: HomeAssistant,
) -> None:
    tree = _sample_tree()
    hass.states.async_set("light.living_1", "on", {"friendly_name": "Living Ceiling"})
    hass.states.async_set("light.living_2", "on", {"friendly_name": "Living Lamp"})
    hass.states.async_set("light.bedroom", "off", {"friendly_name": "Bedroom Light"})
    hass.states.async_set("switch.geyser", "unavailable", {"friendly_name": "Geyser"})

    called: list[str] = []

    async def _slow_or_fast(call: ServiceCall) -> None:
        eid = str(call.data["entity_id"])
        called.append(eid)
        if eid == "light.living_2":
            # Simulate a hung Zigbee device — must time out without blocking living_1!
            await asyncio.sleep(5.0)

    hass.services.async_register("homeassistant", "turn_off", _slow_or_fast)

    executor = Executor(hass, service_timeout_s=1.0)
    decision = Decision(
        "act",
        "ok",
        ops=(
            ResolvedOp(
                act="off",
                entity_ids=(
                    "light.living_1",
                    "light.living_2",
                    "light.bedroom",
                    "switch.geyser",
                ),
                kinds=("light", "switch"),
            ),
        ),
        skipped_unknown=("terrace",),
    )

    receipt = await executor.async_execute_decision(decision, tree)
    status_by_id = {o.entity_id: o.status for o in receipt.outcomes}
    assert status_by_id == {
        "light.living_1": "ok",
        "light.living_2": "failed",
        "light.bedroom": "already",
        "switch.geyser": "unreachable",
    }
    # Bedroom (already off) and Geyser (unavailable) never triggered HA service calls!
    assert sorted(called) == ["light.living_1", "light.living_2"]

    reply, cont, _ = await async_respond_receipt(receipt, tree)
    assert cont is False
    assert "Turned off Living Ceiling" in reply
    assert "Bedroom Light is already off" in reply
    assert "Geyser is unavailable" in reply
    assert "Couldn't update Living Lamp" in reply
    assert "terrace" in reply


async def test_executor_room_grouping_and_no_double_speak_on_compound_ops(
    hass: HomeAssistant,
) -> None:
    tree = _sample_tree()
    hass.states.async_set("light.living_1", "off", {"friendly_name": "Living Ceiling"})
    hass.states.async_set("light.living_2", "off", {"friendly_name": "Living Lamp"})
    hass.services.async_register("homeassistant", "turn_on", AsyncMock())
    hass.services.async_register("homeassistant", "turn_off", AsyncMock())

    sched = VoiceScheduler(hass, "ex_t1", AsyncMock())
    executor = Executor(hass, scheduler=sched)

    # Op 0 turns on all Living Room lights now; Op 1 schedules them off in 10 min.
    decision = Decision(
        "act",
        "ok",
        ops=(
            ResolvedOp(
                act="on",
                entity_ids=("light.living_1", "light.living_2"),
                rooms=("living",),
                kinds=("light",),
            ),
            ResolvedOp(
                act="off",
                entity_ids=("light.living_1", "light.living_2"),
                rooms=("living",),
                kinds=("light",),
                when=WhenSpec(kind="delay", sec=600),
            ),
        ),
    )
    receipt = await executor.async_execute_decision(decision, tree)
    reply, _, _ = await async_respond_receipt(receipt, tree)
    assert "Turned on the Living Room lights." in reply
    assert "Scheduled: Turn off Living Room lights in 10 minutes." in reply
    # Must NOT speak "Turned on" twice!
    assert reply.count("Turned on") == 1
    await sched.async_unload()


async def test_executor_duration_skips_ghost_timer_when_all_unreachable(
    hass: HomeAssistant,
) -> None:
    tree = _sample_tree()
    hass.states.async_set("switch.geyser", "unavailable", {"friendly_name": "Geyser"})
    sched = VoiceScheduler(hass, "ex_t2", AsyncMock())
    executor = Executor(hass, scheduler=sched)

    decision = Decision(
        "act",
        "ok",
        ops=(
            ResolvedOp(
                act="on",
                entity_ids=("switch.geyser",),
                kinds=("switch",),
                when=WhenSpec(kind="duration", sec=900),
            ),
        ),
    )
    receipt = await executor.async_execute_decision(decision, tree)
    assert receipt.scheduled == ()
    assert sched.list_tasks() == ()
    assert receipt.outcomes[0].status == "unreachable"
    await sched.async_unload()


async def test_responder_state_shapes_and_empty_sensors_and_tier2_fallback(
    hass: HomeAssistant,
) -> None:
    tree = _sample_tree()
    hass.states.async_set(
        "cover.curtains",
        "open",
        {"friendly_name": "Living Curtains", "current_position": 50},
    )
    hass.states.async_set("light.living_1", "on", {"friendly_name": "Living Ceiling"})
    hass.states.async_set("light.living_2", "off", {"friendly_name": "Living Lamp"})
    hass.states.async_set(
        "light.bedroom", "unavailable", {"friendly_name": "Bedroom Light"}
    )
    hass.states.async_set(
        "sensor.living_pm25",
        "42",
        {"friendly_name": "Living PM2.5", "unit_of_measurement": "µg/m³"},
    )
    executor = Executor(hass)

    # Partially open cover reports percentage.
    r_cover = await executor.async_execute_decision(
        Decision(
            "answer",
            "ok",
            ops=(
                ResolvedOp(
                    act="state",
                    entity_ids=("cover.curtains",),
                    kinds=("cover",),
                    shape="one",
                    asked="closed",
                ),
            ),
        ),
        tree,
    )
    reply_cover, _, _ = await async_respond_receipt(r_cover, tree)
    assert "50% open" in reply_cover

    # `which` shape lists matching devices + unavailable note and opens mic for follow-up.
    r_which = await executor.async_execute_decision(
        Decision(
            "answer",
            "ok",
            ops=(
                ResolvedOp(
                    act="state",
                    entity_ids=("light.living_1", "light.living_2", "light.bedroom"),
                    kinds=("light",),
                    shape="which",
                    asked="on",
                ),
            ),
        ),
        tree,
    )
    reply_which, cont_which, _ = await async_respond_receipt(r_which, tree)
    assert "Living Ceiling is on." in reply_which
    assert "Bedroom Light is unavailable." in reply_which
    assert cont_which is True

    # Empty sensor match NEVER says "Done."!
    r_empty_sen = await executor.async_execute_decision(
        Decision(
            "answer",
            "ok",
            ops=(ResolvedOp(act="sensors", entity_ids=(), metric="temperature"),),
        ),
        tree,
    )
    reply_empty, _, _ = await async_respond_receipt(r_empty_sen, tree)
    assert "couldn't find any exposed sensors" in reply_empty

    # Tier 2 sensor summary: happy path + graceful fallback on Tier 2 failure.
    r_pm = await executor.async_execute_decision(
        Decision(
            "answer",
            "ok",
            ops=(
                ResolvedOp(
                    act="sensors",
                    entity_ids=("sensor.living_pm25",),
                    metric="air_quality",
                    shape="summary",
                ),
            ),
        ),
        tree,
    )
    good_qa = AsyncMock()
    good_qa.answer.return_value = QaReply(
        text="Living room air quality is moderate at 42 micrograms per cubic meter.",
        usage=PlanUsage(input_tokens=80, output_tokens=15),
    )
    reply_t2, _, usage_t2 = await async_respond_receipt(
        r_pm, tree, utterance="How is air quality?", qa=good_qa
    )
    assert "moderate" in reply_t2
    assert usage_t2.output_tokens == 15

    broken_qa = AsyncMock()
    broken_qa.answer.side_effect = ProviderUnavailableError("timeout")
    reply_fb, _, _ = await async_respond_receipt(
        r_pm, tree, utterance="How is air quality?", qa=broken_qa
    )
    assert "Living PM2.5 is 42 µg/m³" in reply_fb

    # Cloud Q&A: local time answers in 0 ms; disabled Tier 2 gives helpful message.
    time_text, time_usage = await async_respond_cloud_qa(
        hass, "What time is it?", ha_data="time", qa=None
    )
    assert "It's " in time_text and time_usage.input_tokens == 0

    no_t2_text, _ = await async_respond_cloud_qa(hass, "When is Diwali?", qa=None)
    assert "cloud Q&A model" in no_t2_text


async def test_executor_domain_actions_schedules_and_timer_speech(
    hass: HomeAssistant,
) -> None:
    tree = HomeTree.compile(
        HomeInput(
            rooms=(RoomSpec("bedroom", "Bedroom"),),
            devices=(
                DeviceSpec("light.bed", "Bed Light", "light", "bedroom"),
                DeviceSpec("fan.bed", "Bed Fan", "fan", "bedroom"),
                DeviceSpec("cover.bed", "Bed Curtains", "cover", "bedroom"),
                DeviceSpec("climate.bed_ac", "Bed AC", "climate", "bedroom"),
                DeviceSpec("media_player.bed_tv", "Bed TV", "media_player", "bedroom"),
            ),
        )
    )
    hass.states.async_set("light.bed", "on", {"brightness": 128})
    hass.states.async_set("fan.bed", "on", {"percentage": 50})
    hass.states.async_set("cover.bed", "open", {"current_position": 80})
    hass.states.async_set("climate.bed_ac", "cool", {"temperature": 24})
    hass.states.async_set("media_player.bed_tv", "playing", {"is_volume_muted": False})

    calls: list[tuple[str, str, dict[str, object]]] = []

    def _rec(domain: str, service: str) -> None:
        hass.services.async_register(
            domain,
            service,
            lambda c: calls.append((domain, service, dict(c.data))),
        )

    for dom, svc in (
        ("light", "turn_on"),
        ("fan", "set_percentage"),
        ("cover", "set_cover_position"),
        ("climate", "set_hvac_mode"),
        ("climate", "set_temperature"),
        ("media_player", "volume_mute"),
        ("media_player", "volume_set"),
        ("homeassistant", "turn_off"),
    ):
        _rec(dom, svc)

    sched = VoiceScheduler(hass, "ex_dom", AsyncMock())
    executor = Executor(hass, scheduler=sched)

    decision = Decision(
        "act",
        "ok",
        ops=(
            ResolvedOp(
                act="brightness", entity_ids=("light.bed",), kinds=("light",), pct=30
            ),
            ResolvedOp(act="fan_speed", entity_ids=("fan.bed",), kinds=("fan",), pct=75),
            ResolvedOp(
                act="position", entity_ids=("cover.bed",), kinds=("cover",), pct=50
            ),
            ResolvedOp(
                act="climate",
                entity_ids=("climate.bed_ac",),
                kinds=("climate",),
                temp=22.0,
                mode="cool",
            ),
            ResolvedOp(
                act="media",
                entity_ids=("media_player.bed_tv",),
                kinds=("media_player",),
                media="mute",
            ),
            ResolvedOp(
                act="media",
                entity_ids=("media_player.bed_tv",),
                kinds=("media_player",),
                media="vol_set",
                pct=40,
            ),
            ResolvedOp(
                act="off",
                entity_ids=("light.bed",),
                kinds=("light",),
                when=WhenSpec(kind="at", at="23:30"),
            ),
        ),
    )
    receipt = await executor.async_execute_decision(decision, tree)
    assert all(o.status == "ok" for o in receipt.outcomes)
    assert len(receipt.scheduled) == 1
    assert (
        "light",
        "turn_on",
        {"entity_id": "light.bed", "brightness_pct": 30},
    ) in calls
    assert (
        "fan",
        "set_percentage",
        {"entity_id": "fan.bed", "percentage": 75},
    ) in calls
    assert (
        "cover",
        "set_cover_position",
        {"entity_id": "cover.bed", "position": 50},
    ) in calls
    mode_call = (
        "climate",
        "set_hvac_mode",
        {"entity_id": "climate.bed_ac", "hvac_mode": "cool"},
    )
    temp_call = (
        "climate",
        "set_temperature",
        {"entity_id": "climate.bed_ac", "temperature": 22.0},
    )
    assert mode_call in calls and temp_call in calls
    assert calls.index(mode_call) < calls.index(temp_call)
    assert (
        "media_player",
        "volume_mute",
        {"entity_id": "media_player.bed_tv", "is_volume_muted": True},
    ) in calls
    assert (
        "media_player",
        "volume_set",
        {"entity_id": "media_player.bed_tv", "volume_level": 0.4},
    ) in calls

    reply, _, _ = await async_respond_receipt(receipt, tree)
    assert "30%" in reply and "75%" in reply and "50% open" in reply
    assert (
        "22°" in reply
        and "mute" in reply.lower()
        and "40%" in reply
        and "Scheduled:" in reply
    )

    # List schedules and cancel schedule speech.
    r_list = await executor.async_execute_decision(
        Decision("answer", "ok", ops=(ResolvedOp(act="list_timers"),)), tree
    )
    list_reply, _, _ = await async_respond_receipt(r_list, tree)
    assert "1 active schedule" in list_reply
    assert "cancel the light schedule" in list_reply

    r_cancel = await executor.async_execute_decision(
        Decision("act", "ok", ops=(ResolvedOp(act="cancel_timer"),)), tree
    )
    cancel_reply, _, _ = await async_respond_receipt(r_cancel, tree)
    assert "Cancelled:" in cancel_reply
    await sched.async_unload()


async def test_responder_room_named_status_and_concise_many_unavailable(
    hass: HomeAssistant,
) -> None:
    tree = HomeTree.compile(
        HomeInput(
            rooms=(RoomSpec("master", "Master Bedroom"),),
            devices=(
                DeviceSpec("light.mb1", "Bed Lamp", "light", "master"),
                DeviceSpec("light.mb2", "Blade Light", "light", "master"),
                DeviceSpec("light.mb3", "Cove Light", "light", "master"),
                DeviceSpec("light.mb4", "Desk Lamp", "light", "master"),
                DeviceSpec("light.mb5", "Door Lamp", "light", "master"),
            ),
        )
    )
    executor = Executor(hass)
    op = ResolvedOp(
        act="state",
        entity_ids=("light.mb1", "light.mb2", "light.mb3", "light.mb4", "light.mb5"),
        rooms=("master",),
        kinds=("light",),
        shape="any",
        asked="on",
    )

    # 1. All reachable & off -> room-named reply.
    for eid in op.entity_ids:
        hass.states.async_set(eid, "off")
    r_off = await executor.async_execute_decision(
        Decision("answer", "ok", ops=(op,)), tree
    )
    reply_off, cont_off, _ = await async_respond_receipt(r_off, tree)
    assert reply_off == "No, none of the Master Bedroom lights are on."
    assert cont_off is False

    # 2. One reachable off + four unavailable -> concise summary (never lists 4 names).
    for eid in op.entity_ids[1:]:
        hass.states.async_set(eid, "unavailable")
    r_mixed = await executor.async_execute_decision(
        Decision("answer", "ok", ops=(op,)), tree
    )
    reply_mixed, _, _ = await async_respond_receipt(r_mixed, tree)
    assert (
        reply_mixed == "No, none of the reachable Master Bedroom lights are on. "
        "4 Master Bedroom lights are unavailable."
    )

    # 3. All 5 unavailable -> honest all-unavailable reply (never claims "none are on").
    hass.states.async_set("light.mb1", "unavailable")
    r_all_unavail = await executor.async_execute_decision(
        Decision("answer", "ok", ops=(op,)), tree
    )
    reply_all_unavail, _, _ = await async_respond_receipt(r_all_unavail, tree)
    assert reply_all_unavail == "All 5 Master Bedroom lights are unavailable."


async def test_responder_prefixes_room_on_generic_names_and_infers_which(
    hass: HomeAssistant,
) -> None:
    tree = HomeTree.compile(
        HomeInput(
            rooms=(
                RoomSpec("master", "Master Bedroom"),
                RoomSpec("study", "Study Room"),
            ),
            devices=(
                DeviceSpec("climate.master_ac", "AC", "climate", "master"),
                DeviceSpec("climate.study_ac", "AC", "climate", "study"),
            ),
        )
    )
    hass.states.async_set("climate.master_ac", "cool")
    hass.states.async_set("climate.study_ac", "off")
    executor = Executor(hass)

    # Whole-home `any` check prefixes "Master Bedroom" onto generic name "AC".
    r_any = await executor.async_execute_decision(
        Decision(
            "answer",
            "ok",
            ops=(
                ResolvedOp(
                    act="state",
                    entity_ids=("climate.master_ac", "climate.study_ac"),
                    kinds=("climate",),
                    all_home=True,
                    shape="any",
                    asked="on",
                ),
            ),
        ),
        tree,
    )
    reply_any, cont_any, _ = await async_respond_receipt(
        r_any, tree, utterance="Is there any AC on in the house?"
    )
    assert reply_any == "Yes, Master Bedroom AC is on."
    assert cont_any is True

    # Missing shape on "Which room AC is on?" infers `which` (no "Yes," prefix!).
    r_which = await executor.async_execute_decision(
        Decision(
            "answer",
            "ok",
            ops=(
                ResolvedOp(
                    act="state",
                    entity_ids=("climate.master_ac", "climate.study_ac"),
                    kinds=("climate",),
                    all_home=True,
                    shape=None,
                    asked="on",
                ),
            ),
        ),
        tree,
    )
    reply_which, _, _ = await async_respond_receipt(
        r_which, tree, utterance="Which room AC is on?"
    )
    assert reply_which == "Master Bedroom AC is on."


async def test_responder_tier1_ok_fail_reply_truthfulness_gate(
    hass: HomeAssistant,
) -> None:
    tree = _sample_tree()
    hass.services.async_register("homeassistant", "turn_off", AsyncMock())
    executor = Executor(hass)
    op = ResolvedOp(
        act="off",
        entity_ids=("light.living_1", "light.living_2"),
        rooms=("living",),
        kinds=("light",),
    )

    # 1. Clean all-ok -> uses Tier 1 ok_reply.
    hass.states.async_set("light.living_1", "on")
    hass.states.async_set("light.living_2", "on")
    r_ok = await executor.async_execute_decision(Decision("act", "ok", ops=(op,)), tree)
    reply_ok, _, _ = await async_respond_receipt(
        r_ok,
        tree,
        ok_reply="Living room lights are off now.",
        fail_reply="Couldn't turn off the living room lights.",
    )
    assert reply_ok == "Living room lights are off now."

    # 2. Clean all-unreachable/failed -> uses Tier 1 fail_reply.
    hass.states.async_set("light.living_1", "unavailable")
    hass.states.async_set("light.living_2", "unavailable")
    r_fail = await executor.async_execute_decision(Decision("act", "ok", ops=(op,)), tree)
    reply_fail, _, _ = await async_respond_receipt(
        r_fail,
        tree,
        ok_reply="Living room lights are off now.",
        fail_reply="Couldn't turn off the living room lights.",
    )
    assert reply_fail == "Couldn't turn off the living room lights."

    # 3. Mixed receipt (1 ok, 1 unavailable) -> NEVER uses ok_reply/fail_reply!
    hass.states.async_set("light.living_1", "on")
    hass.states.async_set("light.living_2", "unavailable")
    r_mixed = await executor.async_execute_decision(
        Decision("act", "ok", ops=(op,)), tree
    )
    reply_mixed, _, _ = await async_respond_receipt(
        r_mixed,
        tree,
        ok_reply="Living room lights are off now.",
        fail_reply="Couldn't turn off the living room lights.",
    )
    assert "Turned off Living Ceiling." in reply_mixed
    assert "Living Lamp is unavailable." in reply_mixed

    # 4. Pure schedule -> uses Tier 1 ok_reply cleanly.
    sched = VoiceScheduler(hass, "ex_reply", AsyncMock())
    exec_sched = Executor(hass, scheduler=sched)
    r_sched = await exec_sched.async_execute_decision(
        Decision(
            "act",
            "ok",
            ops=(
                ResolvedOp(
                    act="off",
                    entity_ids=("light.living_1",),
                    kinds=("light",),
                    when=WhenSpec(kind="delay", sec=600),
                ),
            ),
        ),
        tree,
    )
    reply_sched, _, _ = await async_respond_receipt(
        r_sched,
        tree,
        ok_reply="Got it, I'll turn off the ceiling light in 10 minutes.",
    )
    assert reply_sched == "Got it, I'll turn off the ceiling light in 10 minutes."
    await sched.async_unload()


async def test_responder_state_call1_yes_no_and_grounded_2nd_pass(
    hass: HomeAssistant,
) -> None:
    tree = HomeTree.compile(
        HomeInput(
            rooms=(
                RoomSpec("mandir", "Mandir"),
                RoomSpec("master", "Master Bedroom"),
            ),
            devices=(
                DeviceSpec("light.mandir", "Mandir Light", "light", "mandir"),
                DeviceSpec("climate.master_ac", "AC", "climate", "master"),
                DeviceSpec("climate.mandir_ac", "AC", "climate", "mandir"),
            ),
        )
    )
    executor = Executor(hass)

    # 1. Single-device yes/no check uses Call-1 ok_reply / fail_reply (0 extra calls).
    qa_mock = AsyncMock()
    hass.states.async_set("light.mandir", "on")
    op_one = ResolvedOp(
        act="state",
        entity_ids=("light.mandir",),
        rooms=("mandir",),
        kinds=("light",),
        shape="one",
        asked="on",
    )
    r_yes = await executor.async_execute_decision(
        Decision("answer", "ok", ops=(op_one,)), tree
    )
    reply_yes, cont_yes, _ = await async_respond_receipt(
        r_yes,
        tree,
        utterance="Mandir ki light chalu hai kya?",
        qa=qa_mock,
        ok_reply="Haan, Mandir ki light chalu hai.",
        fail_reply="Nahi, Mandir ki light band hai.",
    )
    assert reply_yes == "Haan, Mandir ki light chalu hai."
    assert cont_yes is True
    assert qa_mock.answer.call_count == 0  # Zero 2nd pass needed!

    hass.states.async_set("light.mandir", "off")
    r_no = await executor.async_execute_decision(
        Decision("answer", "ok", ops=(op_one,)), tree
    )
    reply_no, cont_no, _ = await async_respond_receipt(
        r_no,
        tree,
        utterance="Mandir ki light chalu hai kya?",
        qa=qa_mock,
        ok_reply="Haan, Mandir ki light chalu hai.",
        fail_reply="Nahi, Mandir ki light band hai.",
    )
    assert reply_no == "Nahi, Mandir ki light band hai."
    assert cont_no is False
    assert qa_mock.answer.call_count == 0

    # 2. Multi-device "which" query uses grounded 2nd pass when qa is provided,
    #    passes climate temperature, preserves continue_conversation=True, and
    #    matched_state_targets returns ONLY the active AC for surgical follow-up!
    hass.states.async_set("climate.master_ac", "cool", {"temperature": 22})
    hass.states.async_set("climate.mandir_ac", "off")
    qa_mock.answer.return_value = QaReply(
        text="Sirf Master Bedroom ka AC 22 degrees pe chalu hai.",
        usage=PlanUsage(input_tokens=120, output_tokens=12),
    )
    r_which = await executor.async_execute_decision(
        Decision(
            "answer",
            "ok",
            ops=(
                ResolvedOp(
                    act="state",
                    entity_ids=("climate.master_ac", "climate.mandir_ac"),
                    kinds=("climate",),
                    all_home=True,
                    shape="which",
                    asked="on",
                ),
            ),
        ),
        tree,
    )
    from custom_components.smart_assist.responder import matched_state_targets

    active = matched_state_targets(r_which)
    assert active == (("climate.master_ac",), ("master",))

    reply_which, cont_which, usage_which = await async_respond_receipt(
        r_which,
        tree,
        utterance="Kaunsa AC chalu hai?",
        qa=qa_mock,
    )
    assert reply_which == "Sirf Master Bedroom ka AC 22 degrees pe chalu hai."
    assert cont_which is True
    assert usage_which.input_tokens == 120
    assert qa_mock.answer.call_count == 1
    assert '"temperature": 22.0' in qa_mock.answer.call_args.args[1]


async def test_climate_tuya_two_step_and_state_confirmation(
    hass: HomeAssistant,
) -> None:
    """Mode+temp sends set_hvac_mode then set_temperature and confirms state."""
    tree = HomeTree.compile(
        HomeInput(
            rooms=(RoomSpec("master", "Master Bedroom"),),
            devices=(
                DeviceSpec(
                    "climate.master_bedroom_ac",
                    "Master Bedroom AC",
                    "climate",
                    "master",
                ),
            ),
        )
    )
    calls: list[tuple[str, dict[str, object]]] = []

    def _tuya_set_hvac_mode(call: object) -> None:
        data = dict(call.data)  # type: ignore[attr-defined]
        calls.append(("set_hvac_mode", data))
        cur = hass.states.get("climate.master_bedroom_ac")
        attrs = dict(cur.attributes) if cur else {}
        hass.states.async_set("climate.master_bedroom_ac", str(data["hvac_mode"]), attrs)

    def _tuya_set_temperature(call: object) -> None:
        # Deliberately ignores hvac_mode just like HA's Tuya climate integration!
        data = dict(call.data)  # type: ignore[attr-defined]
        calls.append(("set_temperature", data))
        cur = hass.states.get("climate.master_bedroom_ac")
        state_val = cur.state if cur else "off"
        attrs = dict(cur.attributes) if cur else {}
        attrs["temperature"] = data["temperature"]
        hass.states.async_set("climate.master_bedroom_ac", state_val, attrs)

    hass.services.async_register("climate", "set_hvac_mode", _tuya_set_hvac_mode)
    hass.services.async_register("climate", "set_temperature", _tuya_set_temperature)
    hass.states.async_set("climate.master_bedroom_ac", "off", {"temperature": 24})

    op_heat_24 = ResolvedOp(
        act="climate",
        entity_ids=("climate.master_bedroom_ac",),
        rooms=("master",),
        kinds=("climate",),
        temp=24.0,
        mode="heat",
    )
    executor = Executor(hass, state_confirm_timeout_s=0.1)

    # 1. Tuya-like AC transitions from off -> heat at 24°C.
    receipt = await executor.async_execute_decision(
        Decision("act", "ok", ops=(op_heat_24,)), tree
    )
    assert receipt.outcomes[0].status == "ok"
    assert [c[0] for c in calls] == ["set_hvac_mode", "set_temperature"]
    assert "hvac_mode" not in calls[1][1]
    st = hass.states.get("climate.master_bedroom_ac")
    assert st is not None and st.state == "heat"
    assert st.attributes["temperature"] == 24.0

    # 2. Delayed cloud state update arrives after service call returns -> confirmed!
    calls.clear()
    hass.states.async_set("climate.master_bedroom_ac", "off", {"temperature": 24})

    async def _delayed_mode(call: object) -> None:
        data = dict(call.data)  # type: ignore[attr-defined]
        calls.append(("set_hvac_mode", data))

        async def _later() -> None:
            await asyncio.sleep(0.02)
            hass.states.async_set(
                "climate.master_bedroom_ac", "heat", {"temperature": 24}
            )

        hass.async_create_task(_later())

    hass.services.async_register("climate", "set_hvac_mode", _delayed_mode)
    r_delayed = await executor.async_execute_decision(
        Decision("act", "ok", ops=(op_heat_24,)), tree
    )
    assert r_delayed.outcomes[0].status == "ok"

    # 3. First call fails -> second call is NOT made and outcome is failed.
    calls.clear()
    hass.states.async_set("climate.master_bedroom_ac", "off", {"temperature": 24})

    def _fail_mode(call: object) -> None:
        calls.append(("set_hvac_mode", dict(call.data)))  # type: ignore[attr-defined]
        raise RuntimeError("cloud error")

    hass.services.async_register("climate", "set_hvac_mode", _fail_mode)
    r_fail1 = await executor.async_execute_decision(
        Decision("act", "ok", ops=(op_heat_24,)), tree
    )
    assert [c[0] for c in calls] == ["set_hvac_mode"]
    assert r_fail1.outcomes[0].status == "failed"

    # 4. Second call fails after first succeeds -> partial outcome, never ok_reply.
    calls.clear()
    hass.states.async_set("climate.master_bedroom_ac", "off", {"temperature": 24})
    hass.services.async_register("climate", "set_hvac_mode", _tuya_set_hvac_mode)

    def _fail_temp(call: object) -> None:
        calls.append(("set_temperature", dict(call.data)))  # type: ignore[attr-defined]
        raise RuntimeError("temp rejected")

    hass.services.async_register("climate", "set_temperature", _fail_temp)
    r_partial = await executor.async_execute_decision(
        Decision("act", "ok", ops=(op_heat_24,)), tree
    )
    assert r_partial.outcomes[0].status == "partial"
    partial_reply, _, _ = await async_respond_receipt(
        r_partial,
        tree,
        ok_reply="Turning on the AC at 24 degrees.",
        fail_reply="Couldn't turn on the AC.",
    )
    assert "heat" in partial_reply.lower()
    assert "temperature" in partial_reply.lower()
    assert partial_reply != "Turning on the AC at 24 degrees."

    # 5. State never changes from off -> unconfirmed, says "still shows off".
    calls.clear()
    hass.states.async_set("climate.master_bedroom_ac", "off", {"temperature": 24})
    hass.services.async_register(
        "climate",
        "set_hvac_mode",
        lambda c: calls.append(("set_hvac_mode", dict(c.data))),
    )
    hass.services.async_register(
        "climate",
        "set_temperature",
        lambda c: calls.append(("set_temperature", dict(c.data))),
    )
    r_unconf = await executor.async_execute_decision(
        Decision("act", "ok", ops=(op_heat_24,)), tree
    )
    assert r_unconf.outcomes[0].status == "unconfirmed"
    assert r_unconf.outcomes[0].detail == "off"
    unconf_reply, _, _ = await async_respond_receipt(
        r_unconf,
        tree,
        ok_reply="Turning on the master bedroom AC in heating mode at 24 degrees.",
        fail_reply="Sorry, I couldn't set the master bedroom AC.",
    )
    assert unconf_reply == "I sent the command, but Master Bedroom AC still shows off."

    # 5b. Climate power on/off also verifies real state change!
    hass.services.async_register("climate", "turn_on", lambda c: None)
    r_on_unconf = await executor.async_execute_decision(
        Decision(
            "act",
            "ok",
            ops=(
                ResolvedOp(
                    act="on",
                    entity_ids=("climate.master_bedroom_ac",),
                    rooms=("master",),
                    kinds=("climate",),
                ),
            ),
        ),
        tree,
    )
    assert r_on_unconf.outcomes[0].status == "unconfirmed"
    assert r_on_unconf.outcomes[0].detail == "off"

    # 6. Scheduled climate op runs both calls in order when fired.
    calls.clear()
    hass.states.async_set("climate.master_bedroom_ac", "off", {"temperature": 22})
    hass.services.async_register("climate", "set_hvac_mode", _tuya_set_hvac_mode)
    hass.services.async_register("climate", "set_temperature", _tuya_set_temperature)
    sched = VoiceScheduler(hass, "clim_sched", executor.async_execute_op)
    exec_with_sched = Executor(hass, scheduler=sched, state_confirm_timeout_s=0.1)
    try:
        sched_op = ResolvedOp(
            act="climate",
            entity_ids=("climate.master_bedroom_ac",),
            rooms=("master",),
            kinds=("climate",),
            temp=24.0,
            mode="heat",
            when=WhenSpec(kind="at", at="20:04"),
        )
        r_sched = await exec_with_sched.async_execute_decision(
            Decision("act", "ok", ops=(sched_op,)), tree
        )
        assert len(r_sched.scheduled) == 1
        popped = sched._remove_task(r_sched.scheduled[0].id)
        assert popped is not None
        sched._spawn_execution(popped)
        await hass.async_block_till_done()
        assert [c[0] for c in calls] == ["set_hvac_mode", "set_temperature"]
        st2 = hass.states.get("climate.master_bedroom_ac")
        assert (
            st2 is not None
            and st2.state == "heat"
            and st2.attributes["temperature"] == 24.0
        )
    finally:
        await sched.async_unload()


async def test_schedule_wording_and_ha_local_intent_bypass(
    hass: HomeAssistant,
) -> None:
    """Schedule replies avoid 'timer' and suggest phrases HA local intents skip."""
    import home_assistant_intents
    from hassil.intents import Intents, TextSlotList
    from hassil.recognize import recognize

    tree = HomeTree.compile(
        HomeInput(
            rooms=(RoomSpec("master", "Master Bedroom"),),
            devices=(DeviceSpec("climate.master_bedroom_ac", "AC", "climate", "master"),),
        )
    )
    sched = VoiceScheduler(hass, "sched_wording", AsyncMock())
    executor = Executor(hass, scheduler=sched)

    # Empty schedule list avoids "timer".
    r_empty = await executor.async_execute_decision(
        Decision("answer", "ok", ops=(ResolvedOp(act="list_timers"),)), tree
    )
    empty_reply, _, _ = await async_respond_receipt(r_empty, tree)
    assert empty_reply == "You have no active schedules."
    assert "timer" not in empty_reply.lower()

    # Active AC schedule suggests "cancel the AC schedule".
    await executor.async_execute_decision(
        Decision(
            "act",
            "ok",
            ops=(
                ResolvedOp(
                    act="climate",
                    entity_ids=("climate.master_bedroom_ac",),
                    rooms=("master",),
                    kinds=("climate",),
                    temp=20.0,
                    mode="heat",
                    when=WhenSpec(kind="at", at="20:04"),
                ),
            ),
        ),
        tree,
    )
    r_active = await executor.async_execute_decision(
        Decision("answer", "ok", ops=(ResolvedOp(act="list_timers"),)), tree
    )
    active_reply, _, _ = await async_respond_receipt(r_active, tree)
    assert "1 active schedule" in active_reply
    assert "Say 'cancel the AC schedule' to cancel it." in active_reply
    assert "timer" not in active_reply.lower()

    # Verify HA built-in local intents intercept "timer" but NOT "schedule".
    intents = Intents.from_dict(home_assistant_intents.get_intents("en"))
    slot_lists = {
        "area": TextSlotList.from_strings(["Master Bedroom"]),
        "name": TextSlotList.from_strings(["AC", "Master Bedroom AC"]),
        "floor": TextSlotList.from_strings(["Upstairs"]),
    }
    assert recognize("Cancel the timer.", intents, slot_lists=slot_lists) is not None
    assert recognize("Cancel the AC schedule.", intents, slot_lists=slot_lists) is None
    assert recognize("Cancel the schedule.", intents, slot_lists=slot_lists) is None
    assert recognize("Cancel all schedules.", intents, slot_lists=slot_lists) is None
    await sched.async_unload()


async def test_duplicate_device_reply_and_media_schedule_summary(
    hass: HomeAssistant,
) -> None:
    """Duplicate device names include room in reply; media schedules use media verb."""
    tree = HomeTree.compile(
        HomeInput(
            rooms=(
                RoomSpec("living_room", "Living Room"),
                RoomSpec("kids_room", "Kids Room"),
                RoomSpec("office", "Study Room"),
            ),
            devices=(
                DeviceSpec("light.living_track", "Track Light", "light", "living_room"),
                DeviceSpec("light.kids_track", "Track Light", "light", "kids_room"),
                DeviceSpec("media_player.sonos", "Sonos", "media_player", "office"),
                DeviceSpec("media_player.tv", "Study TV", "media_player", "office"),
            ),
        )
    )
    hass.states.async_set("light.living_track", "on")
    hass.services.async_register("homeassistant", "turn_off", lambda c: None)

    sched = VoiceScheduler(hass, "media_sched", AsyncMock())
    executor = Executor(hass, scheduler=sched)
    try:
        r_off = await executor.async_execute_decision(
            Decision(
                "act",
                "ok",
                ops=(
                    ResolvedOp(
                        act="off",
                        entity_ids=("light.living_track",),
                        rooms=("living_room",),
                        kinds=("light",),
                    ),
                ),
            ),
            tree,
        )
        reply_off, _, _ = await async_respond_receipt(r_off, tree)
        assert reply_off == "Turned off Living Room Track Light."

        r_media = await executor.async_execute_decision(
            Decision(
                "act",
                "ok",
                ops=(
                    ResolvedOp(
                        act="media",
                        entity_ids=("media_player.sonos", "media_player.tv"),
                        rooms=("office",),
                        kinds=("media_player",),
                        media="stop",
                        when=WhenSpec(kind="at", at="21:00"),
                    ),
                ),
            ),
            tree,
        )
        assert len(r_media.scheduled) == 1
        assert r_media.scheduled[0].summary == "Stop Study Room media players at 9:00 PM"
    finally:
        await sched.async_unload()


async def test_ok_plus_already_uses_crisp_reply(hass: HomeAssistant) -> None:
    """When >=1 target succeeds and others are already in state, speak crisp reply."""
    tree = _sample_tree()
    hass.states.async_set("light.living_1", "on", {"friendly_name": "Living Ceiling"})
    hass.states.async_set("light.living_2", "off", {"friendly_name": "Living Lamp"})

    async def _turn_off(_call: ServiceCall) -> None:
        return

    hass.services.async_register("homeassistant", "turn_off", _turn_off)

    executor = Executor(hass)
    op = ResolvedOp(
        act="off",
        entity_ids=("light.living_1", "light.living_2"),
        rooms=("living",),
        kinds=("light",),
    )
    receipt = await executor.async_execute_decision(
        Decision("act", "ok", ops=(op,)), tree
    )
    assert {o.entity_id: o.status for o in receipt.outcomes} == {
        "light.living_1": "ok",
        "light.living_2": "already",
    }

    # With Tier 1 ok_reply -> speaks ok_reply directly
    reply_llm, _, _ = await async_respond_receipt(
        receipt, tree, ok_reply="Turned off the living room lights."
    )
    assert reply_llm == "Turned off the living room lights."

    # Without ok_reply (Tier 0) -> collapses to room group instead of verbose split
    reply_det, _, _ = await async_respond_receipt(receipt, tree)
    assert reply_det == "Turned off the Living Room lights."

    # When ALL targets are already off -> still reports already off truthfully
    hass.states.async_set("light.living_1", "off", {"friendly_name": "Living Ceiling"})
    receipt_all_already = await executor.async_execute_decision(
        Decision("act", "ok", ops=(op,)), tree
    )
    reply_already, _, _ = await async_respond_receipt(
        receipt_all_already, tree, ok_reply="Turned off the living room lights."
    )
    assert "already off" in reply_already.lower()
