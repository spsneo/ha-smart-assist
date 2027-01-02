"""Tests for the Deterministic Policy & Verification Gate."""

from __future__ import annotations

from custom_components.smart_assist.core.home_tree import (
    DeviceSpec,
    HomeInput,
    HomeTree,
    RoomSpec,
    SensorSpec,
)
from custom_components.smart_assist.core.policy import PolicyConfig, evaluate
from custom_components.smart_assist.core.schema import (
    ClarifySpec,
    PlannedOp,
    PlannerOutput,
    QaSpec,
    WhenSpec,
)
from custom_components.smart_assist.core.session import PendingPlan, SessionState


def _tree() -> HomeTree:
    return HomeTree.compile(
        HomeInput(
            rooms=(
                RoomSpec("mandir", "Mandir", ("Pooja Room",)),
                RoomSpec("study_room", "Study Room", ("Study",)),
                RoomSpec("foyer", "Foyer"),
            ),
            devices=(
                DeviceSpec("light.mandir", "Mandir light", "light", "mandir"),
                DeviceSpec("light.study", "Study light", "light", "study_room"),
                DeviceSpec("fan.study", "Study fan", "fan", "study_room"),
                DeviceSpec("lock.main", "Main door lock", "lock", "foyer"),
            ),
            sensors=(
                SensorSpec("person.saurabh", "Saurabh", "person", "presence"),
                SensorSpec("sensor.aqi", "Home PM2.5", "sensor", "air_quality", "foyer"),
            ),
        )
    )


def test_phonetic_lenient_vs_strict() -> None:
    tree = _tree()
    mandir = tree.resolve_room("mandir")
    assert mandir is not None

    # Lenient: turning off lights on phonetic match proceeds and records phonetic note.
    off_plan = PlannerOutput(
        lane="home",
        ops=(
            PlannedOp(
                act="off",
                rooms=(mandir.handle,),
                kinds=("light",),
                match="phonetic",
            ),
        ),
    )
    dec_off = evaluate(off_plan, tree, SessionState())
    assert dec_off.outcome == "act"
    assert dec_off.phonetic_notes == ("Mandir",)

    # Strict: turning ON lights on phonetic match holds plan and asks confirmation.
    on_plan = PlannerOutput(
        lane="home",
        ops=(
            PlannedOp(
                act="on",
                rooms=(mandir.handle,),
                kinds=("light",),
                match="phonetic",
            ),
        ),
    )
    dec_on = evaluate(on_plan, tree, SessionState())
    assert dec_on.outcome == "ask"
    assert dec_on.ask_kind == "confirm"
    assert dec_on.question == "Did you mean Mandir?"
    assert dec_on.continue_conversation is True


def test_partial_unknown_lenient_vs_strict() -> None:
    tree = _tree()
    study = tree.resolve_room("study_room")
    assert study is not None

    off_plan = PlannerOutput(
        lane="home",
        ops=(PlannedOp(act="off", rooms=(study.handle,), kinds=("light",)),),
        unknown=("blorptang",),
    )
    dec_off = evaluate(off_plan, tree, SessionState())
    assert dec_off.outcome == "act"
    assert dec_off.skipped_unknown == ("blorptang",)

    on_plan = PlannerOutput(
        lane="home",
        ops=(PlannedOp(act="on", rooms=(study.handle,), kinds=("light",)),),
        unknown=("blorptang",),
    )
    dec_on = evaluate(on_plan, tree, SessionState())
    assert dec_on.outcome == "ask"


def test_security_hard_block_allows_read_blocks_mutate() -> None:
    tree = _tree()
    lock = tree.resolve_device("lock.main")
    assert lock is not None

    unlock = PlannerOutput(lane="home", ops=(PlannedOp(act="off", ids=(lock.handle,)),))
    assert evaluate(unlock, tree, SessionState()).outcome == "refuse"

    check = PlannerOutput(
        lane="home", ops=(PlannedOp(act="state", ids=(lock.handle,), asked="locked"),)
    )
    dec = evaluate(check, tree, SessionState())
    assert dec.outcome == "answer"
    assert dec.ops[0].entity_ids == ("lock.main",)


def test_hallucinated_handle_never_acts() -> None:
    tree = _tree()
    bad = PlannerOutput(lane="home", ops=(PlannedOp(act="off", ids=("d999",)),))
    dec = evaluate(bad, tree, SessionState())
    assert dec.outcome == "ask"


def test_whole_home_guard_and_clarify_confirm() -> None:
    tree = _tree()
    on_all = PlannerOutput(
        lane="home", ops=(PlannedOp(act="on", all_home=True, kinds=("light",)),)
    )
    dec = evaluate(on_all, tree, SessionState(), PolicyConfig(allow_whole_home=False))
    assert dec.outcome == "ask"

    # Confirming the held plan proceeds.
    pending = PendingPlan(
        original_utterance="Turn on all lights",
        ops=dec.pending_ops,
        ask_kind="which_room",
        question=dec.question or "",
    )
    confirm_dec = evaluate(
        PlannerOutput(lane="clarify", clarify=ClarifySpec(res="confirm")),
        tree,
        SessionState(pending=pending),
    )
    assert confirm_dec.outcome == "act"
    assert len(confirm_dec.ops[0].entity_ids) == 2


def test_schedule_validation() -> None:
    tree = _tree()
    light = tree.resolve_device("light.study")
    person = tree.resolve_sensor("person.saurabh")
    assert light is not None and person is not None

    good = PlannerOutput(
        lane="home",
        ops=(
            PlannedOp(
                act="off",
                ids=(light.handle,),
                when=WhenSpec(kind="on_state", entity=person.handle, to="not_home"),
            ),
        ),
    )
    dec = evaluate(good, tree, SessionState())
    assert dec.outcome == "act"
    assert dec.ops[0].when is not None
    assert dec.ops[0].when.entity == "person.saurabh"

    bad_sec = PlannerOutput(
        lane="home",
        ops=(
            PlannedOp(
                act="off",
                ids=(light.handle,),
                when=WhenSpec(kind="delay", sec=999_999),
            ),
        ),
    )
    assert evaluate(bad_sec, tree, SessionState()).outcome == "ask"


def test_qa_and_decline_lanes() -> None:
    tree = _tree()
    qa_inline = evaluate(
        PlannerOutput(lane="qa", qa=QaSpec(answer="432.")), tree, SessionState()
    )
    assert qa_inline.outcome == "qa" and qa_inline.qa_answer == "432."

    qa_web = evaluate(
        PlannerOutput(lane="qa", qa=QaSpec(needs_web=True)), tree, SessionState()
    )
    assert qa_web.outcome == "cloud_qa"

    decl = evaluate(
        PlannerOutput(lane="decline", reply="Too complex."), tree, SessionState()
    )
    assert decl.outcome == "decline" and decl.reply == "Too complex."


def test_policy_guards_missing_pct_and_temporal_omission() -> None:
    tree = _tree()
    study = tree.resolve_room("study_room")
    light = tree.resolve_device("light.study")
    assert study is not None and light is not None

    # Brightness without pct must never act.
    no_pct = PlannerOutput(
        lane="home", ops=(PlannedOp(act="brightness", rooms=(study.handle,)),)
    )
    assert evaluate(no_pct, tree, SessionState()).outcome == "ask"

    # Delayed utterance whose plan omitted `when` must never fire immediately.
    missed_when = PlannerOutput(
        lane="home", ops=(PlannedOp(act="off", ids=(light.handle,)),)
    )
    dec = evaluate(
        missed_when,
        tree,
        SessionState(),
        utterance="Turn off the study light in 10 minutes",
    )
    assert dec.outcome == "ask"

    # Read-only state query with kinds and no room defaults to whole-home.
    which_on = PlannerOutput(
        lane="home",
        ops=(PlannedOp(act="state", kinds=("light",), shape="which", asked="on"),),
    )
    dec_q = evaluate(which_on, tree, SessionState())
    assert dec_q.outcome == "answer"
    assert dec_q.ops[0].all_home is True

    # clarify lane without clarify payload safely re-asks instead of crashing.
    pending = PendingPlan(
        original_utterance="Turn on all lights",
        ops=(PlannedOp(act="on", all_home=True, kinds=("light",)),),
        ask_kind="which_room",
        question="Which room?",
    )
    dec_missing = evaluate(
        PlannerOutput(lane="clarify"), tree, SessionState(pending=pending)
    )
    assert dec_missing.outcome == "ask"
    assert dec_missing.question == "Which room?"


def test_sole_device_of_kind_and_media_vol_set() -> None:
    tree = HomeTree.compile(
        HomeInput(
            rooms=(RoomSpec("living", "Living Room"), RoomSpec("bed", "Bedroom")),
            devices=(
                DeviceSpec("media_player.speakers", "Speakers", "media_player", "living"),
                DeviceSpec("vacuum.robo", "Roborock", "vacuum", "living"),
                DeviceSpec("light.l1", "Living Light", "light", "living"),
                DeviceSpec("light.l2", "Bed Light", "light", "bed"),
            ),
        )
    )

    out_pause = PlannerOutput(
        lane="home",
        ops=(PlannedOp(act="media", media="pause"),),
    )
    dec_pause = evaluate(out_pause, tree, SessionState())
    assert dec_pause.outcome == "act"
    assert dec_pause.ops[0].entity_ids == ("media_player.speakers",)

    out_vol = PlannerOutput(
        lane="home",
        ops=(PlannedOp(act="media", media="vol_set", pct=50),),
    )
    dec_vol = evaluate(out_vol, tree, SessionState())
    assert dec_vol.outcome == "act"
    assert dec_vol.ops[0].pct == 50

    out_vol_missing = PlannerOutput(
        lane="home",
        ops=(PlannedOp(act="media", media="vol_set"),),
    )
    assert evaluate(out_vol_missing, tree, SessionState()).outcome == "ask"

    # Unambiguous single percentage in utterance recovers missing vol_set pct.
    dec_vol_rec = evaluate(
        out_vol_missing,
        tree,
        SessionState(),
        utterance="Set outdoor speakers volume to 50%",
    )
    assert dec_vol_rec.outcome == "act"
    assert dec_vol_rec.ops[0].pct == 50

    out_vac = PlannerOutput(
        lane="home",
        ops=(PlannedOp(act="on", kinds=("vacuum",)),),
    )
    dec_vac = evaluate(out_vac, tree, SessionState())
    assert dec_vac.outcome == "act"
    assert dec_vac.ops[0].entity_ids == ("vacuum.robo",)

    out_two_lights = PlannerOutput(
        lane="home",
        ops=(PlannedOp(act="off", kinds=("light",)),),
    )
    assert evaluate(out_two_lights, tree, SessionState()).outcome == "ask"


def test_climate_clock_time_misheard_temp_policy() -> None:
    """Guard climate schedules when clock time is fabricated as temp or bare 24h HH:MM."""
    from custom_components.smart_assist.core.tier0 import try_fast_path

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
    ac = tree.resolve_device("climate.master_bedroom_ac")
    assert ac is not None

    # 1. STT misheard "at 24" -> "at 20:04" (bare 24h + fabricated temp=20): ask!
    misheard_plan = PlannerOutput(
        lane="home",
        ops=(
            PlannedOp(
                act="climate",
                ids=(ac.handle,),
                temp=20.0,
                mode="heat",
                when=WhenSpec(kind="at", at="20:04"),
            ),
        ),
        ok_reply="Master bedroom AC will switch to heating at 20°C at 8:04 PM.",
    )
    dec_ask = evaluate(
        misheard_plan,
        tree,
        SessionState(),
        utterance="Turn on master bedroom AC heating at 20:04.",
    )
    assert dec_ask.outcome == "ask"
    assert dec_ask.question == (
        "I heard 8:04 PM — do you want to schedule the AC for 8:04 PM, "
        "or set a temperature now?"
    )
    assert dec_ask.continue_conversation is True

    # Confirming ("yes" or "schedule it") creates the schedule via PendingPlan.
    pending = PendingPlan(
        original_utterance="Turn on master bedroom AC heating at 20:04.",
        ops=dec_ask.pending_ops,
        ask_kind=dec_ask.ask_kind or "confirm",
        question=dec_ask.question or "",
    )
    session = SessionState(pending=pending)
    clarify_sched = try_fast_path("schedule it", tree, session)
    assert clarify_sched is not None
    dec_sched = evaluate(clarify_sched, tree, session)
    assert dec_sched.outcome == "act"
    assert dec_sched.ops[0].when == WhenSpec(kind="at", at="20:04")

    # 2. Bare 24-hour HH:MM even without fabricated temp still asks.
    bare_24h = PlannerOutput(
        lane="home",
        ops=(
            PlannedOp(
                act="climate",
                ids=(ac.handle,),
                mode="heat",
                when=WhenSpec(kind="at", at="20:04"),
            ),
        ),
    )
    assert (
        evaluate(
            bare_24h,
            tree,
            SessionState(),
            utterance="Turn on master bedroom AC heating at 20:04.",
        ).outcome
        == "ask"
    )

    # 3. Normal spoken schedule with AM/PM and no fabricated temp -> no nagging!
    normal_sched = PlannerOutput(
        lane="home",
        ops=(
            PlannedOp(
                act="climate",
                ids=(ac.handle,),
                mode="heat",
                when=WhenSpec(kind="at", at="20:00"),
            ),
        ),
    )
    dec_normal = evaluate(
        normal_sched,
        tree,
        SessionState(),
        utterance="Turn on the AC heating at 8 PM",
    )
    assert dec_normal.outcome == "act"
    assert dec_normal.ops[0].when == WhenSpec(kind="at", at="20:00")

    # 4. Separate temperature present ("Set the AC to 24 at 8 PM") -> no question!
    explicit_temp = PlannerOutput(
        lane="home",
        ops=(
            PlannedOp(
                act="climate",
                ids=(ac.handle,),
                temp=24.0,
                mode="cool",
                when=WhenSpec(kind="at", at="20:00"),
            ),
        ),
    )
    dec_explicit = evaluate(
        explicit_temp,
        tree,
        SessionState(),
        utterance="Set the AC to 24 at 8 PM",
    )
    assert dec_explicit.outcome == "act"
    assert dec_explicit.ops[0].when == WhenSpec(kind="at", at="20:00")

    # 5. Turning OFF the AC at 11 PM -> no question (mode=="off" or act=="off")!
    off_mode = PlannerOutput(
        lane="home",
        ops=(
            PlannedOp(
                act="climate",
                ids=(ac.handle,),
                mode="off",
                when=WhenSpec(kind="at", at="23:00"),
            ),
        ),
    )
    assert (
        evaluate(
            off_mode, tree, SessionState(), utterance="Turn off the AC at 11 PM"
        ).outcome
        == "act"
    )
    off_act = PlannerOutput(
        lane="home",
        ops=(
            PlannedOp(
                act="off",
                ids=(ac.handle,),
                when=WhenSpec(kind="at", at="23:00"),
            ),
        ),
    )
    assert (
        evaluate(
            off_act, tree, SessionState(), utterance="Turn off the AC at 11 PM"
        ).outcome
        == "act"
    )


def test_duplicate_device_phonetic_prompt_and_confirm_with_picked() -> None:
    """Duplicate device names include room in prompt; confirm+picked honors picked."""
    tree = HomeTree.compile(
        HomeInput(
            rooms=(
                RoomSpec("living_room", "Living Room"),
                RoomSpec("kids_room", "Kids Room"),
            ),
            devices=(
                DeviceSpec("light.living_track", "Track Light", "light", "living_room"),
                DeviceSpec("light.kids_track", "Track Light", "light", "kids_room"),
            ),
        )
    )
    living_t = tree.resolve_device("light.living_track")
    kids_t = tree.resolve_device("light.kids_track")
    assert living_t is not None and kids_t is not None

    # 1. Phonetic guess on a duplicate device name includes its room name.
    dec_ask = evaluate(
        PlannerOutput(
            lane="home",
            ops=(PlannedOp(act="on", ids=(living_t.handle,), match="phonetic"),),
        ),
        tree,
        SessionState(),
    )
    assert dec_ask.outcome == "ask"
    assert dec_ask.question == "Did you mean Living Room Track Light?"

    # 2. If Tier 1 replies clarify confirm + picked=kids_track, honor picked!
    pending = PendingPlan(
        original_utterance="Turn on the Zoom track light.",
        ops=dec_ask.pending_ops,
        ask_kind="confirm",
        question=dec_ask.question or "",
    )
    dec_pick = evaluate(
        PlannerOutput(
            lane="clarify",
            clarify=ClarifySpec(res="confirm", picked=kids_t.handle),
        ),
        tree,
        SessionState(pending=pending),
    )
    assert dec_pick.outcome == "act"
    assert dec_pick.ops[0].entity_ids == ("light.kids_track",)

    # 3. Stray clarify with no pending plan declines without keeping mic open.
    dec_stray = evaluate(
        PlannerOutput(lane="clarify", clarify=ClarifySpec(res="confirm")),
        tree,
        SessionState(),
    )
    assert dec_stray.outcome == "decline"
    assert dec_stray.continue_conversation is False
