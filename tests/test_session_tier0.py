"""Tests for SessionStore, Personal Phrase Cache, and Tier 0 fast-path."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from custom_components.smart_assist.core.home_tree import (
    DeviceSpec,
    HomeInput,
    HomeTree,
    RoomSpec,
)
from custom_components.smart_assist.core.schema import PlannedOp, WhenSpec
from custom_components.smart_assist.core.session import (
    PendingPlan,
    PhraseCache,
    SessionState,
    SessionStore,
    TurnRecord,
)
from custom_components.smart_assist.core.tier0 import try_fast_path


def _tree() -> HomeTree:
    return HomeTree.compile(
        HomeInput(
            rooms=(
                RoomSpec("study_room", "Study Room", ("Study",)),
                RoomSpec("mandir", "Mandir", ("Pooja Room",)),
                RoomSpec("living_room", "Living Room", ("Hall",)),
            ),
            devices=(
                DeviceSpec("light.study", "Study light", "light", "study_room"),
                DeviceSpec("light.mandir", "Mandir light", "light", "mandir"),
                DeviceSpec("light.lamp1", "Lamp", "light", "living_room"),
                DeviceSpec("light.lamp2", "Lamp", "light", "study_room"),
            ),
        )
    )


def test_tier0_exact_device_and_room_kind() -> None:
    tree = _tree()
    session = SessionState()

    out = try_fast_path("Turn off the study light!", tree, session)
    assert out is not None
    assert out.lane == "home"
    assert out.ops[0].act == "off"
    assert out.ops[0].ids == (tree.resolve_device("light.study").handle,)  # type: ignore[union-attr]

    out_room = try_fast_path("Switch off pooja room lights", tree, session)
    assert out_room is not None
    assert out_room.ops[0].rooms == (tree.resolve_room("mandir").handle,)  # type: ignore[union-attr]
    assert out_room.ops[0].match == "alias"

    out_state = try_fast_path("Is the mandir light on?", tree, session)
    assert out_state is not None
    assert out_state.ops[0].act == "state"
    assert out_state.ops[0].asked == "on"


def test_tier0_never_guesses_on_complex_or_ambiguous() -> None:
    tree = _tree()
    session = SessionState()

    assert try_fast_path("Turn off the lamp", tree, session) is None  # 2 lamps
    assert try_fast_path("Turn off all the lights except study", tree, session) is None
    assert try_fast_path("Turn off study light in 10 minutes", tree, session) is None
    assert try_fast_path("Turn off study light and mandir light", tree, session) is None
    assert try_fast_path("Mandir ki light band karo", tree, session) is None


def test_tier0_pending_micro_replies() -> None:
    tree = _tree()
    pending = PendingPlan(
        original_utterance="Turn on manfire lights",
        ops=(PlannedOp(act="on", rooms=("r2",), kinds=("light",), match="phonetic"),),
        ask_kind="confirm",
        question="Did you mean Mandir?",
    )
    session = SessionState(pending=pending)

    yes = try_fast_path("Yes!", tree, session)
    assert yes is not None and yes.lane == "clarify"
    assert yes.clarify is not None and yes.clarify.res == "confirm"

    no = try_fast_path("never mind", tree, session)
    assert no is not None and no.clarify is not None and no.clarify.res == "cancel"

    # A new command while pending falls through to Tier 1.
    assert try_fast_path("Never mind, turn on study light", tree, session) is None


def test_phrase_cache_learns_hinglish_and_invalidates_on_fingerprint() -> None:
    tree = _tree()
    cache = PhraseCache(max_size=2)
    mandir = tree.resolve_room("mandir")
    assert mandir is not None
    ops = (PlannedOp(act="off", rooms=(mandir.handle,), kinds=("light",), match="alias"),)

    assert cache.learn(tree.fingerprint, "study_room", "Mandir ki light band karo", ops)
    hit = try_fast_path(
        "  mandir ki light band karo! ",
        tree,
        SessionState(),
        phrase_cache=cache,
        heard_in="study_room",
    )
    assert hit is not None and hit.ops == ops

    # Different topology fingerprint misses automatically.
    assert cache.lookup("other_fp", "study_room", "Mandir ki light band karo") is None

    # Non-cacheable ops (scheduled or memory-dependent) are rejected.
    sched_op = (
        PlannedOp(
            act="off",
            rooms=(mandir.handle,),
            when=WhenSpec(kind="delay", sec=600),
        ),
    )
    assert cache.learn(tree.fingerprint, None, "turn off in 10 min", sched_op) is False
    mem_op = (PlannedOp(act="off", ids=("d1",), match="memory"),)
    assert cache.learn(tree.fingerprint, None, "turn them off", mem_op) is False


def test_session_store_ttl_and_rolling_window() -> None:
    now = datetime(2026, 12, 29, 10, 0, tzinfo=UTC)
    store = SessionStore(ttl=timedelta(minutes=5), clock=lambda: now)
    for i in range(6):
        store.record_turn("c1", TurnRecord(user=f"u{i}", reply=f"r{i}"))
    assert len(store.get("c1").recent_turns) == 4
    assert store.get("c1").recent_turns[0].user == "u2"

    now = now + timedelta(minutes=6)
    assert store.get("c1").recent_turns == []


def test_phrase_cache_canonicalizes_handles_and_per_entity_invalidates() -> None:
    tree1 = _tree()
    cache = PhraseCache()
    mandir = tree1.resolve_room("mandir")
    study = tree1.resolve_device("light.study")
    assert mandir is not None and study is not None

    cache.learn(
        tree1.fingerprint,
        None,
        "Mandir ki light band karo",
        (PlannedOp(act="off", rooms=(mandir.handle,), kinds=("light",), match="alias"),),
        tree=tree1,
        ok_reply="Mandir ki light band kar di.",
        fail_reply="Mandir ki light band nahi ho saki.",
    )
    cache.learn(
        tree1.fingerprint,
        None,
        "Study batti off",
        (PlannedOp(act="off", ids=(study.handle,), match="alias"),),
        tree=tree1,
    )

    # Polite edges normalize to the same cache key.
    hit_polite = cache.lookup(
        tree1.fingerprint, None, "Please mandir ki light band karo thanks", tree=tree1
    )
    assert hit_polite is not None
    assert hit_polite[0].rooms == ("mandir",)

    # Adding a brand-new device shifts short handles (d1..d5) and fingerprint,
    # yet BOTH cached entries remain valid because they stored real HA IDs!
    tree2 = HomeTree.compile(
        HomeInput(
            rooms=(
                RoomSpec("study_room", "Study Room", ("Study",)),
                RoomSpec("mandir", "Mandir", ("Pooja Room",)),
                RoomSpec("living_room", "Living Room", ("Hall",)),
            ),
            devices=(
                DeviceSpec("light.aaa_new", "New Light", "light", "living_room"),
                DeviceSpec("light.study", "Study light", "light", "study_room"),
                DeviceSpec("light.mandir", "Mandir light", "light", "mandir"),
            ),
        )
    )
    assert tree2.fingerprint != tree1.fingerprint
    assert (
        cache.lookup(tree2.fingerprint, None, "Study batti off", tree=tree2) is not None
    )
    assert (
        cache.lookup(tree2.fingerprint, None, "Mandir ki light band karo", tree=tree2)
        is not None
    )

    # Removing light.study auto-evicts ONLY the study entry; mandir stays cached!
    tree3 = HomeTree.compile(
        HomeInput(
            rooms=(RoomSpec("mandir", "Mandir", ("Pooja Room",)),),
            devices=(DeviceSpec("light.mandir", "Mandir light", "light", "mandir"),),
        )
    )
    assert cache.lookup(tree3.fingerprint, None, "Study batti off", tree=tree3) is None
    assert (
        cache.lookup(tree3.fingerprint, None, "Mandir ki light band karo", tree=tree3)
        is not None
    )
    assert len(cache) == 1

    # Storage round-trip ignores malformed records and preserves valid ones.
    payload = cache.to_storage()
    payload.append({"phrase": "broken", "ops": "not-a-list"})
    restored = PhraseCache()
    assert restored.load_storage(payload) == 1
    restored_entry = restored.lookup_entry(
        tree3.fingerprint, None, "Mandir ki light band karo", tree=tree3
    )
    assert restored_entry is not None
    assert restored_entry.ok_reply == "Mandir ki light band kar di."
    assert restored_entry.fail_reply == "Mandir ki light band nahi ho saki."


def test_phrase_cache_cross_room_explicit_vs_scoped_heard_in() -> None:
    tree = _tree()
    cache = PhraseCache()
    mandir = tree.resolve_room("mandir")
    living = tree.resolve_room("living_room")
    assert mandir is not None and living is not None

    # Explicit command learned from living_room hits from study_room too!
    cache.learn(
        tree.fingerprint,
        "living_room",
        "Mandir ki light band karo",
        (PlannedOp(act="off", rooms=(mandir.handle,), kinds=("light",), match="alias"),),
        tree=tree,
    )
    assert (
        cache.lookup(
            tree.fingerprint, "study_room", "Mandir ki light band karo", tree=tree
        )
        is not None
    )

    # `heard_in`-dependent command stays strictly scoped to living_room!
    cache.learn(
        tree.fingerprint,
        "living_room",
        "Lights off here",
        (
            PlannedOp(
                act="off", rooms=(living.handle,), kinds=("light",), match="heard_in"
            ),
        ),
        tree=tree,
    )
    assert (
        cache.lookup(tree.fingerprint, "living_room", "Lights off here", tree=tree)
        is not None
    )
    assert (
        cache.lookup(tree.fingerprint, "study_room", "Lights off here", tree=tree) is None
    )

    # Even if Tier 1 omits match="heard_in" on an implicit local command, keep it scoped.
    cache.learn(
        tree.fingerprint,
        "living_room",
        "Lights band karo",
        (PlannedOp(act="off", rooms=(living.handle,), kinds=("light",), match="exact"),),
        tree=tree,
    )
    assert (
        cache.lookup(tree.fingerprint, "living_room", "Lights band karo", tree=tree)
        is not None
    )
    assert (
        cache.lookup(tree.fingerprint, "study_room", "Lights band karo", tree=tree)
        is None
    )

    # Naming the current room explicitly IS safe to reuse from another room.
    cache.learn(
        tree.fingerprint,
        "living_room",
        "Hall lights band karo",
        (PlannedOp(act="off", rooms=(living.handle,), kinds=("light",), match="alias"),),
        tree=tree,
    )
    assert (
        cache.lookup(tree.fingerprint, "study_room", "Hall lights band karo", tree=tree)
        is not None
    )

    # Duplicate device name ("Lamp" in both living_room & study_room) stays room-scoped.
    lamp1 = tree.resolve_device("light.lamp1")
    study_light = tree.resolve_device("light.study")
    assert lamp1 is not None and study_light is not None
    cache.learn(
        tree.fingerprint,
        "living_room",
        "Lamp band karo",
        (PlannedOp(act="off", ids=(lamp1.handle,), match="exact"),),
        tree=tree,
    )
    assert (
        cache.lookup(tree.fingerprint, "living_room", "Lamp band karo", tree=tree)
        is not None
    )
    assert (
        cache.lookup(tree.fingerprint, "study_room", "Lamp band karo", tree=tree) is None
    )

    # Globally unique device name spoken in its own room IS safe across rooms.
    cache.learn(
        tree.fingerprint,
        "study_room",
        "Study light band karo",
        (PlannedOp(act="off", ids=(study_light.handle,), match="exact"),),
        tree=tree,
    )
    assert (
        cache.lookup(tree.fingerprint, "living_room", "Study light band karo", tree=tree)
        is not None
    )


def test_hindi_normalization_and_phrase_cache_hygiene() -> None:
    """Devanagari combining marks stay intact; wake-words and long rambles don't cache."""
    from custom_components.smart_assist.core.session import normalize_utterance

    tree = _tree()
    study_light = tree.resolve_device("light.study")
    assert study_light is not None

    # Devanagari vowel signs (matras) and halant must NOT turn into spaces.
    assert normalize_utterance("क्या स्टडी रूम का एसी ऑन है?") == "क्या स्टडी रूम का एसी ऑन है"

    cache = PhraseCache()
    op = (PlannedOp(act="off", ids=(study_light.handle,), match="exact"),)

    # Bare wake-words never cache.
    assert cache.learn(tree.fingerprint, None, "Okay Nabu", op, tree=tree) is False
    assert cache.learn(tree.fingerprint, None, "Hey Jarvis", op, tree=tree) is False

    # Overly long rambling phrases (>10 words) never cache.
    long_phrase = "I just asked you to turn off the study light and not the fan"
    assert cache.learn(tree.fingerprint, None, long_phrase, op, tree=tree) is False

    # Freshly learned entry can be evicted cleanly on correction.
    assert (
        cache.learn(tree.fingerprint, None, "Study light band karo", op, tree=tree)
        is True
    )
    assert cache.forget_recent() is True
    assert (
        cache.lookup(tree.fingerprint, None, "Study light band karo", tree=tree) is None
    )
