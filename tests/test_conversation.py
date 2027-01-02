"""End-to-end HA tests for Smart Assist conversation entity, sensor, and services."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry

from custom_components.smart_assist.const import (
    CONF_DAILY_TOKEN_BUDGET,
    CONF_TIER1_API_KEY,
    CONF_TIER1_MODEL,
    CONF_TIER1_PROVIDER,
    CONF_TIER2_MODE,
    DOMAIN,
    PROVIDER_SARVAM,
    SERVICE_CANCEL_SCHEDULE,
    SERVICE_CLEAR_PHRASE_CACHE,
    TIER2_DISABLED,
)
from custom_components.smart_assist.core.schema import (
    AskSpec,
    PlannedOp,
    PlannerOutput,
    PlannerResponse,
    PlanUsage,
    QaSpec,
    WhenSpec,
)
from custom_components.smart_assist.providers import (
    ProviderAuthError,
    ProviderUnavailableError,
)


async def _setup_home_and_entry(
    hass: HomeAssistant,
    planner_mock: AsyncMock,
    *,
    options: dict[str, object] | None = None,
) -> tuple[MockConfigEntry, str]:
    area_reg = ar.async_get(hass)
    ent_reg = er.async_get(hass)
    mandir = area_reg.async_get_area_by_name("Mandir") or area_reg.async_create(
        "Mandir", aliases={"Pooja Room"}
    )

    dummy_entry = MockConfigEntry(domain="test_dev", data={})
    dummy_entry.add_to_hass(hass)

    e_mandir = ent_reg.async_get_or_create("light", "test_dev", "mandir_l")
    ent_reg.async_update_entity(e_mandir.entity_id, area_id=mandir.id)
    hass.states.async_set(e_mandir.entity_id, "on", {"friendly_name": "Mandir Light"})
    async_expose_entity(hass, conversation.DOMAIN, e_mandir.entity_id, True)

    hass.states.async_set("lock.front_door", "locked", {"friendly_name": "Front Door"})
    async_expose_entity(hass, conversation.DOMAIN, "lock.front_door", True)

    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Smart Assist (deepseekv4.1-flash-1214)",
        data={
            CONF_TIER1_PROVIDER: PROVIDER_SARVAM,
            CONF_TIER1_API_KEY: "test-key",
            CONF_TIER1_MODEL: "deepseekv4.1-flash-1214",
            CONF_TIER2_MODE: TIER2_DISABLED,
        },
        options=options or {},
    )
    entry.add_to_hass(hass)

    with (
        patch(
            "custom_components.smart_assist.build_planner",
            return_value=planner_mock,
        ),
        patch(
            "custom_components.smart_assist.build_qa_provider",
            return_value=AsyncMock(),
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    conv_entry = next(
        e
        for e in ent_reg.entities.values()
        if e.config_entry_id == entry.entry_id and e.domain == "conversation"
    )
    return entry, conv_entry.entity_id


async def test_tier0_and_phrase_cache_learning_end_to_end(
    ha_ready: HomeAssistant,
) -> None:
    hass = ha_ready
    turn_off_calls: list[dict[str, object]] = []
    hass.services.async_register(
        "homeassistant",
        "turn_off",
        lambda call: turn_off_calls.append(dict(call.data)),
    )

    planner = AsyncMock()
    planner.plan.return_value = PlannerResponse(
        output=PlannerOutput(
            lane="home",
            ops=(PlannedOp(act="off", rooms=("r1",), kinds=("light",), match="alias"),),
            ok_reply="Mandir ki light band kar di.",
            fail_reply="Mandir ki light band nahi ho saki.",
        ),
        usage=PlanUsage(input_tokens=300, output_tokens=20, cached_tokens=250),
        model="deepseekv4.1-flash-1214",
    )

    entry, agent_id = await _setup_home_and_entry(hass, planner)

    # 1. Exact English command hits Tier 0 -> 0 LLM calls!
    res0 = await conversation.async_converse(
        hass, "Turn off Mandir Light", None, Context(), agent_id=agent_id
    )
    assert "Turned off Mandir Light" in res0.response.speech["plain"]["speech"]
    assert planner.plan.call_count == 0
    assert len(turn_off_calls) == 1

    # 2. First Hinglish command goes to Tier 1, speaks ok_reply, and caches both replies.
    res1 = await conversation.async_converse(
        hass, "Mandir ki light band karo", None, Context(), agent_id=agent_id
    )
    assert res1.response.speech["plain"]["speech"] == "Mandir ki light band kar di."
    assert planner.plan.call_count == 1
    assert len(entry.runtime_data.phrase_cache) == 1

    # 3. Second Hinglish command hits PhraseCache -> 0 LLM calls, replays ok_reply!
    res2 = await conversation.async_converse(
        hass, "Please mandir ki light band karo", None, Context(), agent_id=agent_id
    )
    assert res2.response.speech["plain"]["speech"] == "Mandir ki light band kar di."
    assert planner.plan.call_count == 1

    # 4. If Mandir Light is unavailable, cached fail_reply speaks in 0 LLM calls!
    hass.states.async_set(
        "light.test_dev_mandir_l", "unavailable", {"friendly_name": "Mandir Light"}
    )
    res3 = await conversation.async_converse(
        hass, "Mandir ki light band karo", None, Context(), agent_id=agent_id
    )
    assert res3.response.speech["plain"]["speech"] == "Mandir ki light band nahi ho saki."
    assert planner.plan.call_count == 1

    # Diagnostics redacts API keys and exposes full traces + phrase cache.
    from custom_components.smart_assist.diagnostics import (
        async_get_config_entry_diagnostics,
    )

    diag = await async_get_config_entry_diagnostics(hass, entry)
    assert diag["entry"]["data"][CONF_TIER1_API_KEY] == "**REDACTED**"
    assert diag["phrase_cache"]["count"] == 1
    assert len(diag["traces"]) == 4
    assert diag["traces"][1]["tier"] == "tier1"
    assert diag["traces"][1]["learned_phrase"] is True
    assert diag["traces"][2]["tier"] == "tier0"
    assert diag["traces"][2]["ops"][0]["act"] == "off"

    # Diagnostic latency sensor updates live with tier/token attributes.
    latency_ids = [
        st.entity_id
        for st in hass.states.async_all("sensor")
        if "last_response_latency" in st.entity_id
    ]
    assert len(latency_ids) == 1
    lat_state = hass.states.get(latency_ids[0])
    assert lat_state is not None
    assert float(lat_state.state) >= 0.0
    assert lat_state.attributes["tier"] == "tier0"
    assert lat_state.attributes["outcome"] == "act"

    # Clear phrase cache service clears learned phrases.
    await hass.services.async_call(DOMAIN, SERVICE_CLEAR_PHRASE_CACHE, blocking=True)
    assert len(entry.runtime_data.phrase_cache) == 0

    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_multi_turn_clarification_security_decline_and_qa(
    ha_ready: HomeAssistant,
) -> None:
    hass = ha_ready
    hass.services.async_register("homeassistant", "turn_on", AsyncMock())
    lock_calls: list[object] = []
    hass.services.async_register("lock", "unlock", lambda c: lock_calls.append(c))

    # Turn 1: planner returns phonetic match on non-lenient `on` -> Policy asks confirm!
    planner = AsyncMock()
    planner.plan.side_effect = [
        PlannerResponse(
            output=PlannerOutput(
                lane="home",
                ops=(
                    PlannedOp(
                        act="on", rooms=("r1",), kinds=("light",), match="phonetic"
                    ),
                ),
            ),
            usage=PlanUsage(input_tokens=200, output_tokens=15),
        ),
        # Turn 3: security unlock attempt -> Policy hard-blocks!
        PlannerResponse(
            output=PlannerOutput(
                lane="home",
                ops=(PlannedOp(act="on", ids=("d2",)),),
            ),
        ),
        # Turn 4: decline irrelevant task
        PlannerResponse(
            output=PlannerOutput(
                lane="decline",
                reply=(
                    "I'm set up for home control and quick questions, so I'll skip that."
                ),
            ),
        ),
        # Turn 5: basic inline Q&A
        PlannerResponse(
            output=PlannerOutput(lane="qa", qa=QaSpec(answer="24 times 18 is 432.")),
        ),
        # Turn 6: planner explicit ask + cancel
        PlannerResponse(
            output=PlannerOutput(
                lane="home",
                ask=AskSpec(kind="which_room", question="Which room did you mean?"),
            ),
        ),
    ]

    entry, agent_id = await _setup_home_and_entry(hass, planner)

    # Turn 1: held for confirmation, mic stays open.
    hass.states.async_set(
        "light.test_dev_mandir_l", "off", {"friendly_name": "Mandir Light"}
    )
    r1 = await conversation.async_converse(
        hass, "Turn on manfire lights", None, Context(), agent_id=agent_id
    )
    assert r1.continue_conversation is True
    assert "Mandir" in r1.response.speech["plain"]["speech"]

    # Turn 2: "Yes" resolves via Tier 0 in 0 LLM calls and executes!
    r2 = await conversation.async_converse(
        hass, "Yes", r1.conversation_id, Context(), agent_id=agent_id
    )
    assert r2.continue_conversation is False
    assert "Turned on Mandir Light" in r2.response.speech["plain"]["speech"]
    assert planner.plan.call_count == 1  # "Yes" did NOT call Tier 1!

    # Turn 3: Security refusal
    r3 = await conversation.async_converse(
        hass, "Unlock the front door", None, Context(), agent_id=agent_id
    )
    assert "locks" in r3.response.speech["plain"]["speech"].lower()
    assert lock_calls == []

    # Turn 4: Decline
    r4 = await conversation.async_converse(
        hass, "Write a Python script for me", None, Context(), agent_id=agent_id
    )
    assert "skip" in r4.response.speech["plain"]["speech"].lower()

    # Turn 5: Inline Q&A
    r5 = await conversation.async_converse(
        hass, "What is 24 times 18?", None, Context(), agent_id=agent_id
    )
    assert "432" in r5.response.speech["plain"]["speech"]

    # Turn 6 + Turn 7: Ask then cancel via Tier 0
    r6 = await conversation.async_converse(
        hass, "Turn it on", None, Context(), agent_id=agent_id
    )
    assert r6.continue_conversation is True
    r7 = await conversation.async_converse(
        hass, "cancel", r6.conversation_id, Context(), agent_id=agent_id
    )
    assert "cancelled" in r7.response.speech["plain"]["speech"].lower()

    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_sensor_updates_on_voice_schedule_and_cancel_service(
    ha_ready: HomeAssistant,
) -> None:
    hass = ha_ready
    planner = AsyncMock()
    planner.plan.return_value = PlannerResponse(
        output=PlannerOutput(
            lane="home",
            ops=(
                PlannedOp(
                    act="off",
                    rooms=("r1",),
                    kinds=("light",),
                    when=WhenSpec(kind="delay", sec=600),
                ),
            ),
        )
    )
    entry, agent_id = await _setup_home_and_entry(hass, planner)

    sensor_ids = [
        st.entity_id
        for st in hass.states.async_all("sensor")
        if "scheduled_voice_tasks" in st.entity_id
    ]
    assert len(sensor_ids) == 1
    sensor_id = sensor_ids[0]
    assert hass.states.get(sensor_id).state == "0"  # type: ignore[union-attr]

    r1 = await conversation.async_converse(
        hass, "Turn off mandir light in 10 minutes", None, Context(), agent_id=agent_id
    )
    assert "Scheduled:" in r1.response.speech["plain"]["speech"]
    st = hass.states.get(sensor_id)
    assert st is not None and st.state == "1"
    assert len(st.attributes["tasks"]) == 1

    # Cancel via HA service -> sensor updates immediately back to 0.
    await hass.services.async_call(
        DOMAIN, SERVICE_CANCEL_SCHEDULE, {"schedule_id": "all"}, blocking=True
    )
    assert hass.states.get(sensor_id).state == "0"  # type: ignore[union-attr]

    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_auth_error_triggers_reauth_timeout_and_budget_guard(
    ha_ready: HomeAssistant,
) -> None:
    hass = ha_ready
    planner = AsyncMock()
    planner.plan.side_effect = [
        ProviderUnavailableError("timed out"),
        ProviderAuthError("invalid key"),
    ]
    entry, agent_id = await _setup_home_and_entry(hass, planner)

    # 1. Timeout/unavailable returns crisp speech and never hangs.
    r_err = await conversation.async_converse(
        hass, "Do something complex", None, Context(), agent_id=agent_id
    )
    assert (
        "couldn't reach the planner" in r_err.response.speech["plain"]["speech"].lower()
    )

    # 2. Auth error triggers HA reauth flow.
    with patch.object(entry, "async_start_reauth") as mock_reauth:
        r_auth = await conversation.async_converse(
            hass, "Do another complex thing", None, Context(), agent_id=agent_id
        )
        assert "api key" in r_auth.response.speech["plain"]["speech"].lower()
        mock_reauth.assert_called_once_with(hass)

    # 3. Daily token budget blocks LLM calls when exhausted.
    entry.runtime_data.budget.daily_limit = 100
    entry.runtime_data.budget.release(150, 0)
    r_budget = await conversation.async_converse(
        hass, "What is the capital of France?", None, Context(), agent_id=agent_id
    )
    assert "daily token budget" in r_budget.response.speech["plain"]["speech"].lower()
    assert planner.plan.call_count == 2  # Never called a 3rd time!

    assert await hass.config_entries.async_unload(entry.entry_id)

    # Verify options budget setting loads cleanly too.
    planner2 = AsyncMock()
    entry2, agent_id2 = await _setup_home_and_entry(
        hass, planner2, options={CONF_DAILY_TOKEN_BUDGET: 50_000}
    )
    assert entry2.runtime_data.budget.daily_limit == 50_000

    # Empty/whitespace utterance returns concise prompt without calling LLM.
    r_empty = await conversation.async_converse(
        hass, "   ", None, Context(), agent_id=agent_id2
    )
    assert "how can i help" in r_empty.response.speech["plain"]["speech"].lower()
    assert planner2.plan.call_count == 0

    # HomeTree cache reuses object across turns and invalidates on exposure update.
    tree_a, _ = entry2.runtime_data.get_home_tree(hass)
    tree_b, _ = entry2.runtime_data.get_home_tree(hass)
    assert tree_a is tree_b
    hass.states.async_set("light.new_porch", "off", {"friendly_name": "Porch Light"})
    async_expose_entity(hass, conversation.DOMAIN, "light.new_porch", True)
    await hass.async_block_till_done()
    tree_c, _ = entry2.runtime_data.get_home_tree(hass)
    assert tree_c is not tree_a
    assert tree_c.resolve_device("light.new_porch") is not None

    assert await hass.config_entries.async_unload(entry2.entry_id)


async def test_unconfirmed_climate_skips_ok_reply_and_phrase_learning(
    ha_ready: HomeAssistant,
) -> None:
    """When climate stays off after service calls, never speak ok_reply or learn."""
    hass = ha_ready
    area_reg = ar.async_get(hass)
    ent_reg = er.async_get(hass)
    master = area_reg.async_get_area_by_name("Master Bedroom") or area_reg.async_create(
        "Master Bedroom"
    )
    dummy = MockConfigEntry(domain="test_ac", data={})
    dummy.add_to_hass(hass)
    ac_ent = ent_reg.async_get_or_create("climate", "test_ac", "master_ac")
    ent_reg.async_update_entity(ac_ent.entity_id, area_id=master.id)
    hass.states.async_set(
        ac_ent.entity_id,
        "off",
        {"friendly_name": "Master Bedroom AC", "temperature": 24},
    )
    async_expose_entity(hass, conversation.DOMAIN, ac_ent.entity_id, True)

    # Register services that do NOT change HA state (simulating silent cloud miss).
    hass.services.async_register("climate", "set_hvac_mode", lambda call: None)
    hass.services.async_register("climate", "set_temperature", lambda call: None)

    planner = AsyncMock()
    entry, agent_id = await _setup_home_and_entry(hass, planner)
    entry.runtime_data.executor._state_confirm_timeout_s = 0.05

    tree, _ = entry.runtime_data.get_home_tree(hass)
    ac_dev = tree.resolve_device(ac_ent.entity_id)
    assert ac_dev is not None

    planner.plan.return_value = PlannerResponse(
        output=PlannerOutput(
            lane="home",
            ops=(
                PlannedOp(
                    act="climate",
                    ids=(ac_dev.handle,),
                    temp=24.0,
                    mode="heat",
                ),
            ),
            ok_reply="Turning on the master bedroom AC in heating mode at 24 degrees.",
            fail_reply="Sorry, I couldn't set the master bedroom AC.",
        ),
        usage=PlanUsage(input_tokens=300, output_tokens=20, cached_tokens=250),
        model="deepseekv4.1-flash-1214",
        raw_text='{"lane":"home","ops":[{"act":"climate","temp":24,"mode":"heat"}]}',
    )

    res = await conversation.async_converse(
        hass,
        "Turn on AC heating in master bedroom to 24 degree centigrade.",
        None,
        Context(),
        agent_id=agent_id,
    )
    speech = res.response.speech["plain"]["speech"]
    assert speech == "I sent the command, but Master Bedroom AC still shows off."
    assert len(entry.runtime_data.phrase_cache) == 0

    trace = entry.runtime_data.traces[-1]
    assert trace["learned_phrase"] is False
    assert (
        trace["raw_plan"]
        == '{"lane":"home","ops":[{"act":"climate","temp":24,"mode":"heat"}]}'
    )
    op_trace = trace["ops"][0]
    assert op_trace["temp"] == 24.0
    assert op_trace["mode"] == "heat"
    assert op_trace["outcomes"] == [
        {"entity_id": ac_ent.entity_id, "status": "unconfirmed", "detail": "off"}
    ]

    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_heard_in_uses_room_handle_and_correction_evicts_phrase_cache(
    ha_ready: HomeAssistant,
) -> None:
    """Dynamic prompt uses room handle (not raw area_id) and corrections evict cache."""
    hass = ha_ready
    area_reg = ar.async_get(hass)
    ent_reg = er.async_get(hass)
    from homeassistant.helpers import device_registry as dr

    dev_reg = dr.async_get(hass)
    # Simulate an area whose area_id ("office") differs from its name ("Study Room").
    office_area = area_reg.async_create("Office")
    area_reg.async_update(office_area.id, name="Study Room")

    dummy = MockConfigEntry(domain="test_office", data={})
    dummy.add_to_hass(hass)
    sat_dev = dev_reg.async_get_or_create(
        config_entry_id=dummy.entry_id,
        identifiers={("test_office", "mic1")},
        name="Study Mic",
    )
    dev_reg.async_update_device(sat_dev.id, area_id=office_area.id)

    e_main = ent_reg.async_get_or_create("cover", "test_office", "main_curtain")
    ent_reg.async_update_entity(e_main.entity_id, area_id=office_area.id)
    hass.states.async_set(
        e_main.entity_id, "open", {"friendly_name": "Study Room Main Curtain"}
    )
    async_expose_entity(hass, conversation.DOMAIN, e_main.entity_id, True)

    e_sheer = ent_reg.async_get_or_create("cover", "test_office", "sheer_curtain")
    ent_reg.async_update_entity(e_sheer.entity_id, area_id=office_area.id)
    hass.states.async_set(
        e_sheer.entity_id, "open", {"friendly_name": "Study Room Sheer Curtain"}
    )
    async_expose_entity(hass, conversation.DOMAIN, e_sheer.entity_id, True)

    hass.services.async_register("cover", "close_cover", lambda c: None)

    planner = AsyncMock()
    entry, agent_id = await _setup_home_and_entry(hass, planner)
    tree, _ = entry.runtime_data.get_home_tree(hass)
    study_room = tree.resolve_room(office_area.id)
    d_main = tree.resolve_device(e_main.entity_id)
    d_sheer = tree.resolve_device(e_sheer.entity_id)
    assert study_room is not None and d_main is not None and d_sheer is not None

    # Turn 1: mis-closes both curtains and learns the phrase.
    planner.plan.return_value = PlannerResponse(
        output=PlannerOutput(
            lane="home",
            ops=(PlannedOp(act="off", ids=(d_main.handle, d_sheer.handle)),),
            ok_reply="Closing the study room curtains.",
        ),
        usage=PlanUsage(input_tokens=300, output_tokens=20, cached_tokens=250),
        model="deepseekv4.1-flash-1214",
    )
    res1 = await conversation.async_converse(
        hass,
        "Close study room share curtain",
        None,
        Context(),
        agent_id=agent_id,
        device_id=sat_dev.id,
    )
    # Prompt must pass room handle ("r..."), NEVER raw area_id ("office").
    sent_user_prompt = planner.plan.call_args.args[1]
    assert f'"heard_in":"{study_room.handle}"' in sent_user_prompt
    assert f'"heard_in":"{office_area.id}"' not in sent_user_prompt
    assert len(entry.runtime_data.phrase_cache) == 1

    # Turn 2: user corrects Smart Assist in the same conversation -> evicts Turn 1 cache!
    planner.plan.return_value = PlannerResponse(
        output=PlannerOutput(
            lane="home",
            ops=(PlannedOp(act="off", ids=(d_sheer.handle,), match="memory"),),
        ),
        usage=PlanUsage(input_tokens=300, output_tokens=20, cached_tokens=250),
        model="deepseekv4.1-flash-1214",
    )
    await conversation.async_converse(
        hass,
        "I just asked you to close study room sheer curtain and not the main curtain",
        res1.conversation_id,
        Context(),
        agent_id=agent_id,
        device_id=sat_dev.id,
    )
    assert len(entry.runtime_data.phrase_cache) == 0

    assert await hass.config_entries.async_unload(entry.entry_id)
