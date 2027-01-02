"""Deterministic Policy & Verification Gate.

No AI model ever calls Home Assistant directly. Every PlannerOutput passes through
evaluate(), which verifies Assist exposure, enforces security hard-blocks, applies
strict vs lenient risk rules for phonetic guesses and partial unknown mentions,
validates schedules, and holds ambiguous plans in session memory instead of
half-acting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Literal

from .home_tree import CompiledDevice, CompiledRoom, HomeTree
from .schema import (
    ActionKind,
    AskedState,
    AskKind,
    MatchQuality,
    PlannedOp,
    PlannerOutput,
    QueryShape,
    WhenSpec,
)
from .session import PendingPlan, SessionState

type Outcome = Literal[
    "act", "answer", "ask", "refuse", "decline", "qa", "cloud_qa", "cancel"
]

MAX_SCHEDULE_SECONDS = 86_400
_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")

READ_ONLY_ACTIONS: frozenset[str] = frozenset({"state", "sensors", "list_timers"})

# Action -> implied device kind when the planner omits `kinds` on a room/floor scope.
_IMPLIED_KIND: dict[str, tuple[str, ...]] = {
    "brightness": ("light",),
    "position": ("cover",),
    "fan_speed": ("fan",),
    "climate": ("climate",),
    "media": ("media_player",),
}

# Safety net: if an utterance clearly specifies a delay, duration, clock time, or
# state trigger, never execute immediately without a parsed `when` schedule.
_TEMPORAL_GUARD_RE = re.compile(
    r"\b(?:in\s+(?:\d+|a|an|one|two|three|five|ten|fifteen|twenty|thirty|half)\s+"
    r"(?:second|sec|minute|min|hour|hr)s?"
    r"|for\s+(?:\d+|a|an|one|two|three|five|ten|fifteen|twenty|thirty|half\s+an?)\s+"
    r"(?:second|sec|minute|min|hour|hr)s?"
    r"|at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)\b"
    r"|when\s+i\s+(?:leave|arrive|get\s+home|wake\s+up))\b",
    re.IGNORECASE,
)

# Never power off a TV/speaker when the user asked to mute/pause/change volume.
_MEDIA_GUARD_RE = re.compile(
    r"\b(?:mute|unmute|pause|resume|volume|louder|quieter)\b", re.IGNORECASE
)
_PCT_EXTRACT_RE = re.compile(r"\b(\d{1,3})\s*%")
_CLOCK_TIME_RE = re.compile(
    r"\b(?P<h>\d{1,2}):(?P<m>\d{2})(?:\s*(?P<ampm>a\.?m\.?|p\.?m\.?))?\b"
    r"|\b(?P<h2>\d{1,2})\s*(?P<ampm2>a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE,
)
_TEMP_NUM_RE = re.compile(r"\b\d{1,2}(?:\.\d+)?\b")

_ON_WITH_PCT_ACTION: dict[str, ActionKind] = {
    "light": "brightness",
    "cover": "position",
    "fan": "fan_speed",
}


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    allow_whole_home: bool = False


@dataclass(frozen=True, slots=True)
class ResolvedOp:
    """A verified, concrete operation mapped to real Home Assistant IDs."""

    act: ActionKind
    entity_ids: tuple[str, ...] = ()
    rooms: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()
    all_home: bool = False
    metric: str | None = None
    pct: int | None = None
    temp: float | None = None
    mode: str | None = None
    media: str | None = None
    shape: QueryShape | None = None
    asked: AskedState | None = None
    when: WhenSpec | None = None
    timer_id: str | None = None
    match: MatchQuality = "exact"


@dataclass(frozen=True, slots=True)
class Decision:
    """Whole-turn verdict produced before anything touches Home Assistant."""

    outcome: Outcome
    reason: str
    ops: tuple[ResolvedOp, ...] = ()
    question: str | None = None
    ask_kind: AskKind | None = None
    candidates: tuple[str, ...] = ()
    pending_ops: tuple[PlannedOp, ...] = ()
    reply: str | None = None
    ok_reply: str | None = None
    fail_reply: str | None = None
    qa_answer: str | None = None
    ha_data: str | None = None
    skipped_unknown: tuple[str, ...] = ()
    phonetic_notes: tuple[str, ...] = ()
    continue_conversation: bool = False
    meta: dict[str, object] = field(default_factory=dict)


def is_lenient_op(op: PlannedOp) -> bool:
    """Low-risk ops where phonetic recovery or partial unknown mentions may proceed.

    Turning lights off or reading status cannot accidentally turn on an appliance,
    open a curtain, or schedule an unwanted timer.
    """
    if op.when is not None:
        return False
    if op.act in READ_ONLY_ACTIONS:
        return True
    return op.act == "off" and (not op.kinds or set(op.kinds) == {"light"})


def _validate_schedule(when: WhenSpec, tree: HomeTree) -> str | None:
    if when.kind in ("delay", "duration"):
        if when.sec is None or not 1 <= when.sec <= MAX_SCHEDULE_SECONDS:
            return "the requested delay or duration is missing or out of range"
        return None
    if when.kind == "at":
        if when.at is None or not _HHMM_RE.match(when.at):
            return "the requested clock time is invalid"
        return None
    if when.kind == "on_state":
        if when.entity is None or when.to is None:
            return "the trigger condition is incomplete"
        if tree.resolve_any_entity(when.entity) is None:
            return "the trigger entity is not exposed to Smart Assist"
        return None
    return "unsupported schedule kind"


def _resolve_trigger(when: WhenSpec | None, tree: HomeTree) -> WhenSpec | None:
    if when is None or when.kind != "on_state" or when.entity is None:
        return when
    target = tree.resolve_any_entity(when.entity)
    if target is None:
        return when
    return replace(when, entity=target.entity_id)


def _format_list(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} or {items[1]}"
    return f"{', '.join(items[:-1])}, or {items[-1]}"


def _extract_single_pct(utterance: str) -> int | None:
    """Extract an unambiguous single 0..100 percentage from an utterance."""
    if not utterance:
        return None
    matches = _PCT_EXTRACT_RE.findall(utterance)
    if len(matches) != 1:
        return None
    val = int(matches[0])
    return val if 0 <= val <= 100 else None


def _format_hhmm_12h(hhmm: str) -> str:
    """Format 'HH:MM' into a natural spoken 12-hour label like '8:04 PM'."""
    hour_s, min_s = hhmm.split(":", 1)
    hour, minute = int(hour_s), int(min_s)
    suffix = "AM" if hour < 12 else "PM"
    hour12 = hour % 12 or 12
    return f"{hour12}:{minute:02d} {suffix}"


def _check_climate_clock_ambiguity(
    raw_ops: tuple[PlannedOp, ...],
    resolved_list: list[ResolvedOp],
    utterance: str,
) -> Decision | None:
    """Guard against climate schedules where a clock time was double-used as temp or
    looks like an STT 24-hour mishearing (e.g. '20:04' instead of '24')."""
    if not utterance:
        return None
    clock_matches = list(_CLOCK_TIME_RE.finditer(utterance))
    if not clock_matches:
        return None
    without_clock = _CLOCK_TIME_RE.sub(" ", utterance)
    if _TEMP_NUM_RE.search(without_clock):
        return None

    has_bare_24h = any(
        m.group("h") is not None and m.group("ampm") is None for m in clock_matches
    )
    for res in resolved_list:
        if (
            res.act == "climate"
            and res.mode != "off"
            and res.when is not None
            and res.when.kind == "at"
            and res.when.at is not None
            and (res.temp is not None or has_bare_24h)
        ):
            time_label = _format_hhmm_12h(res.when.at)
            return Decision(
                "ask",
                "climate schedule clock time may be a misheard temperature",
                ask_kind="confirm",
                question=(
                    f"I heard {time_label} — do you want to schedule the AC for "
                    f"{time_label}, or set a temperature now?"
                ),
                pending_ops=raw_ops,
                continue_conversation=True,
            )
    return None


def _disambiguated_device_name(dev: CompiledDevice, tree: HomeTree) -> str:
    """Prefix room name when another exposed device in HomeTree shares `dev.name`."""
    if not dev.room_id:
        return dev.name
    folded = dev.name.casefold()
    duplicate = sum(1 for d in tree.devices if d.name.casefold() == folded) > 1
    if not duplicate and len(dev.name.split()) > 1:
        return dev.name
    rm = tree.resolve_room(dev.room_id)
    if rm is None or rm.name.casefold() in folded:
        return dev.name
    return f"{rm.name} {dev.name}"


def _resolve_op(
    op: PlannedOp,
    tree: HomeTree,
    heard_in: str | None,
    *,
    utterance: str = "",
) -> tuple[ResolvedOp | None, str | None, bool, tuple[str, ...]]:
    """Validate and resolve handles to real HA IDs.

    Returns (resolved_op, error_reason, is_security_blocked, phonetic_notes).
    """
    if op.when is not None and (sched_err := _validate_schedule(op.when, tree)):
        return None, sched_err, False, ()

    # Normalize cover position=0 to off (close) and require level/temp params.
    effective_act: ActionKind = op.act
    effective_pct = op.pct
    if (
        op.act == "media"
        and op.media == "vol_set"
        and effective_pct is None
        and (extracted := _extract_single_pct(utterance)) is not None
    ):
        effective_pct = extracted
    if op.act == "position" and op.pct == 0:
        effective_act = "off"
        effective_pct = None
    elif op.act in ("brightness", "position", "fan_speed") and (
        effective_pct is None or not 0 <= effective_pct <= 100
    ):
        return None, f"{op.act} requires a percentage between 0 and 100", False, ()
    elif op.act == "climate" and op.temp is None and op.mode is None:
        return None, "climate requires a temperature or mode", False, ()
    elif (
        op.act == "media"
        and op.media == "vol_set"
        and (effective_pct is None or not 0 <= effective_pct <= 100)
    ):
        return None, "vol_set requires a volume percentage between 0 and 100", False, ()

    if op.act == "list_timers":
        return ResolvedOp(act="list_timers"), None, False, ()
    if op.act == "cancel_timer":
        return (
            ResolvedOp(act="cancel_timer", timer_id=op.timer_id, match=op.match),
            None,
            False,
            (),
        )

    # Read-only sensor metrics (e.g., air quality, temperature, openings).
    if op.act == "sensors":
        room_objs: list[CompiledRoom] = []
        for r_key in op.rooms:
            if (rm := tree.resolve_room(r_key)) is None:
                return None, f"unknown room handle {r_key!r}", False, ()
            room_objs.append(rm)
        floor_ids: list[str] = []
        for f_key in op.floors:
            if (fl := tree.resolve_floor(f_key)) is None:
                return None, f"unknown floor handle {f_key!r}", False, ()
            floor_ids.append(fl.id)

        sensor_ids: list[str] = []
        if op.ids:
            for s_key in op.ids:
                if (sen := tree.resolve_sensor(s_key)) is None:
                    return None, f"unknown sensor handle {s_key!r}", False, ()
                sensor_ids.append(sen.entity_id)
        else:
            matched_sensors = tree.sensors_matching(
                metric=op.metric,
                room_ids=tuple(r.id for r in room_objs),
                floor_ids=tuple(floor_ids),
                all_home=op.all_home or (not room_objs and not floor_ids),
            )
            sensor_ids = [s.entity_id for s in matched_sensors]
        phonetic = (
            tuple(r.name for r in room_objs)
            if op.match == "phonetic" and room_objs
            else ()
        )
        return (
            ResolvedOp(
                act="sensors",
                entity_ids=tuple(sensor_ids),
                rooms=tuple(r.id for r in room_objs),
                all_home=op.all_home or (not room_objs and not floor_ids),
                metric=op.metric,
                shape=op.shape or "summary",
                match=op.match,
            ),
            None,
            False,
            phonetic,
        )

    is_read = op.act in READ_ONLY_ACTIONS

    # Direct entity handles/IDs.
    if op.ids:
        devices: list[CompiledDevice] = []
        sensor_ids_for_state: list[str] = []
        for key in op.ids:
            dev = tree.resolve_device(key)
            if dev is not None:
                if dev.security and not is_read:
                    return None, "security-restricted device", True, ()
                devices.append(dev)
                continue
            sen = tree.resolve_sensor(key)
            if sen is not None and is_read:
                sensor_ids_for_state.append(sen.entity_id)
                continue
            return None, f"unknown or unexposed entity {key!r}", False, ()

        kinds = tuple(sorted({d.kind for d in devices}))
        if (
            effective_act == "on"
            and effective_pct is not None
            and len(kinds) == 1
            and kinds[0] in _ON_WITH_PCT_ACTION
        ):
            effective_act = _ON_WITH_PCT_ACTION[kinds[0]]
        rooms = tuple(dict.fromkeys(d.room_id for d in devices if d.room_id))
        entity_ids = tuple(
            dict.fromkeys([*(d.entity_id for d in devices), *sensor_ids_for_state])
        )
        phonetic = (
            tuple(_disambiguated_device_name(d, tree) for d in devices)
            if op.match == "phonetic"
            else ()
        )
        return (
            ResolvedOp(
                act=effective_act,
                entity_ids=entity_ids,
                rooms=rooms,
                kinds=kinds,
                pct=effective_pct,
                temp=op.temp,
                mode=op.mode,
                media=op.media,
                shape=op.shape,
                asked=op.asked,
                when=_resolve_trigger(op.when, tree),
                match=op.match,
            ),
            None,
            False,
            phonetic,
        )

    # Scoped by room / floor / whole_home / heard_in.
    room_objs = []
    for r_key in op.rooms:
        if (rm := tree.resolve_room(r_key)) is None:
            return None, f"unknown room {r_key!r}", False, ()
        room_objs.append(rm)
    floor_ids = []
    for f_key in op.floors:
        if (fl := tree.resolve_floor(f_key)) is None:
            return None, f"unknown floor {f_key!r}", False, ()
        floor_ids.append(fl.id)
    excl_room_ids: list[str] = []
    for r_key in op.excl_rooms:
        if (rm := tree.resolve_room(r_key)) is None:
            return None, f"unknown excluded room {r_key!r}", False, ()
        excl_room_ids.append(rm.id)
    excl_entity_ids: list[str] = []
    for d_key in op.excl_ids:
        if (dev := tree.resolve_device(d_key)) is None:
            return None, f"unknown excluded device {d_key!r}", False, ()
        excl_entity_ids.append(dev.entity_id)

    # If no room/floor/all_home was given:
    # - exclusions ("except study") imply all_home,
    # - read-only queries with kinds ("Which lights are on?") imply all_home,
    # - otherwise fall back to heard_in,
    # - if still unscoped and the home has EXACTLY ONE exposed device of the
    #   requested kind (e.g., sole TV/speaker or sole vacuum), target it directly.
    effective_rooms = [r.id for r in room_objs]
    effective_match = op.match
    effective_all_home = op.all_home
    effective_kinds = op.kinds or _IMPLIED_KIND.get(effective_act, ())
    if not effective_rooms and not floor_ids and not effective_all_home:
        if excl_room_ids or excl_entity_ids or (is_read and effective_kinds):
            effective_all_home = True
        elif heard_in and (heard_room := tree.resolve_room(heard_in)) is not None:
            effective_rooms = [heard_room.id]
            effective_match = "heard_in"
        elif effective_kinds:
            sole_candidates = tree.devices_matching(
                all_home=True,
                kinds=effective_kinds,
                include_security=is_read,
            )
            if len(sole_candidates) == 1:
                dev = sole_candidates[0]
                return (
                    ResolvedOp(
                        act=effective_act,
                        entity_ids=(dev.entity_id,),
                        rooms=(dev.room_id,) if dev.room_id else (),
                        kinds=(dev.kind,),
                        pct=effective_pct,
                        temp=op.temp,
                        mode=op.mode,
                        media=op.media,
                        shape=op.shape,
                        asked=op.asked,
                        when=_resolve_trigger(op.when, tree),
                        match=effective_match,
                    ),
                    None,
                    False,
                    (),
                )

    if not effective_rooms and not floor_ids and not effective_all_home:
        return None, "no room, floor, or device specified", False, ()

    if (
        effective_act == "on"
        and effective_pct is not None
        and len(effective_kinds) == 1
        and effective_kinds[0] in _ON_WITH_PCT_ACTION
    ):
        effective_act = _ON_WITH_PCT_ACTION[effective_kinds[0]]

    # Whole-home / room action with no kind specified (e.g. "Turn off everything").
    if not effective_kinds and not is_read:
        return None, "no kind of device specified", False, ()

    matched_devs = tree.devices_matching(
        room_ids=effective_rooms,
        floor_ids=floor_ids,
        kinds=effective_kinds,
        all_home=effective_all_home,
        exclude_room_ids=excl_room_ids,
        exclude_entity_ids=excl_entity_ids,
        include_security=is_read,
    )
    if not matched_devs:
        return None, "no exposed devices matched the target scope", False, ()

    resolved_rooms = tuple(
        dict.fromkeys(
            effective_rooms or [d.room_id for d in matched_devs if d.room_id is not None]
        )
    )
    phonetic = (
        tuple(r.name for r in room_objs) if op.match == "phonetic" and room_objs else ()
    )
    return (
        ResolvedOp(
            act=effective_act,
            entity_ids=tuple(d.entity_id for d in matched_devs),
            rooms=resolved_rooms,
            kinds=tuple(sorted({d.kind for d in matched_devs})),
            all_home=effective_all_home,
            pct=effective_pct,
            temp=op.temp,
            mode=op.mode,
            media=op.media,
            shape=op.shape,
            asked=op.asked,
            when=_resolve_trigger(op.when, tree),
            match=effective_match,
        ),
        None,
        False,
        phonetic,
    )


def _is_resolved_lenient(op: ResolvedOp) -> bool:
    if op.when is not None:
        return False
    if op.act in READ_ONLY_ACTIONS:
        return True
    return op.act == "off" and bool(op.kinds) and set(op.kinds) == {"light"}


def _evaluate_clarify(
    output: PlannerOutput,
    tree: HomeTree,
    pending: PendingPlan,
    config: PolicyConfig,
    heard_in: str | None,
) -> Decision:
    if output.clarify is None:
        return Decision(
            "ask",
            "clarify lane missing clarify payload",
            ask_kind=pending.ask_kind,
            question=pending.question,
            candidates=pending.candidates,
            pending_ops=pending.ops,
            continue_conversation=True,
        )
    res = output.clarify.res
    if res == "cancel":
        return Decision("cancel", "user cancelled pending plan", reply="Okay, cancelled.")

    if res == "confirm":
        # If the model also specified a valid `picked` handle alongside confirm,
        # honor the explicit handle instead of silently acting on the old guess.
        if output.clarify.picked and (
            tree.resolve_device(output.clarify.picked) is not None
            or tree.resolve_room(output.clarify.picked) is not None
        ):
            res = "pick"
        else:
            # User confirmed the held plan; upgrade phonetic matches to exact.
            confirmed_ops = tuple(
                replace(op, match="exact") if op.match == "phonetic" else op
                for op in pending.ops
            )
            return _evaluate_home_ops(
                confirmed_ops,
                unknown=(),
                ask=None,
                tree=tree,
                config=PolicyConfig(allow_whole_home=True),
                heard_in=heard_in,
            )

    if res == "pick":
        picked = output.clarify.picked
        if not picked:
            return Decision(
                "ask",
                "clarification reply did not pick a candidate",
                ask_kind=pending.ask_kind,
                question=pending.question,
                candidates=pending.candidates,
                pending_ops=pending.ops,
                continue_conversation=True,
            )
        if (dev := tree.resolve_device(picked)) is not None:
            updated = tuple(
                replace(op, ids=(dev.handle,), rooms=(), all_home=False, match="exact")
                for op in pending.ops
            )
        elif (rm := tree.resolve_room(picked)) is not None:
            updated = tuple(
                replace(op, rooms=(rm.handle,), all_home=False, match="exact")
                for op in pending.ops
            )
        else:
            return Decision(
                "ask",
                "picked candidate is not in HomeTree",
                ask_kind=pending.ask_kind,
                question=pending.question,
                candidates=pending.candidates,
                pending_ops=pending.ops,
                continue_conversation=True,
            )
        return _evaluate_home_ops(
            updated,
            unknown=(),
            ask=None,
            tree=tree,
            config=config,
            heard_in=heard_in,
        )

    # res == "modify": evaluate the newly supplied ops directly.
    return _evaluate_home_ops(
        output.ops,
        unknown=output.unknown,
        ask=output.ask,
        tree=tree,
        config=config,
        heard_in=heard_in,
    )


def _is_empty_placeholder(op: PlannedOp) -> bool:
    return (
        op.act not in ("list_timers", "cancel_timer")
        and not op.ids
        and not op.rooms
        and not op.floors
        and not op.all_home
        and not op.kinds
        and not op.metric
    )


def _hydrate_memory_ops(
    ops: tuple[PlannedOp, ...], session: SessionState
) -> tuple[PlannedOp, ...]:
    """Fill missing target ids/rooms from the last turn when match=='memory'."""
    if not session.recent_turns:
        return ops
    last = session.recent_turns[-1]
    hydrated: list[PlannedOp] = []
    for op in ops:
        if (
            op.match == "memory"
            and not op.ids
            and not op.rooms
            and not op.floors
            and not op.all_home
        ):
            if last.entity_ids:
                op = replace(op, ids=last.entity_ids)
            elif last.rooms:
                op = replace(op, rooms=last.rooms)
        hydrated.append(op)
    return tuple(hydrated)


def _evaluate_home_ops(
    ops: tuple[PlannedOp, ...],
    *,
    unknown: tuple[str, ...],
    ask: object | None,
    tree: HomeTree,
    config: PolicyConfig,
    heard_in: str | None,
    utterance: str = "",
    session: SessionState | None = None,
    ok_reply: str | None = None,
    fail_reply: str | None = None,
) -> Decision:
    from .schema import AskSpec

    if isinstance(ask, AskSpec):
        return Decision(
            "ask",
            f"planner requested clarification ({ask.kind})",
            ask_kind=ask.kind,
            question=ask.question,
            candidates=ask.candidates,
            pending_ops=ops,
            continue_conversation=True,
        )

    if session is not None:
        ops = _hydrate_memory_ops(ops, session)

    # Drop empty placeholder ops when the model also populated `unknown`.
    if unknown:
        ops = tuple(op for op in ops if not _is_empty_placeholder(op))

    if not ops:
        if unknown:
            names = _format_list(list(unknown))
            return Decision(
                "ask",
                f"unrecognized target {names}",
                ask_kind="which_room",
                question=(
                    f"I didn't recognize {names}. Which room or device did you mean?"
                ),
                continue_conversation=True,
            )
        return Decision(
            "ask",
            "no actionable operations in plan",
            ask_kind="which_kind",
            question="Which device or room did you mean?",
            continue_conversation=True,
        )

    resolved_list: list[ResolvedOp] = []
    phonetic_notes: list[str] = []
    strict_phonetic_names: list[str] = []

    for op in ops:
        resolved, err, security_blocked, notes = _resolve_op(
            op, tree, heard_in, utterance=utterance
        )
        if security_blocked:
            return Decision(
                "refuse",
                "security-restricted action blocked by policy",
                reply="I can't control locks, alarms, or entry doors by voice.",
            )
        if resolved is None:
            ask_kind: AskKind = (
                "which_kind" if err == "no kind of device specified" else "which_room"
            )
            question = (
                "Which kind of device do you mean — lights, fans, or something else?"
                if ask_kind == "which_kind"
                else "Which room or device did you mean?"
            )
            return Decision(
                "ask",
                err or "could not resolve target",
                ask_kind=ask_kind,
                question=question,
                pending_ops=ops,
                continue_conversation=True,
            )
        resolved_list.append(resolved)
        if notes:
            phonetic_notes.extend(notes)
            if not _is_resolved_lenient(resolved):
                strict_phonetic_names.extend(notes)

    all_lenient = all(_is_resolved_lenient(r) for r in resolved_list)

    # Strict phonetic matches must be confirmed before acting.
    if strict_phonetic_names:
        unique_names = list(dict.fromkeys(strict_phonetic_names))
        return Decision(
            "ask",
            "phonetic match on a non-lenient action requires confirmation",
            ask_kind="confirm",
            question=f"Did you mean {_format_list(unique_names)}?",
            candidates=tuple(unique_names),
            pending_ops=ops,
            continue_conversation=True,
        )

    # Unknown mentions on a non-lenient command hold the entire plan (never half-act).
    if unknown and not all_lenient:
        names = _format_list(list(unknown))
        return Decision(
            "ask",
            f"unknown mention {names} on a non-lenient action",
            ask_kind="which_room",
            question=f"I didn't recognize {names}. Which room did you mean?",
            pending_ops=ops,
            continue_conversation=True,
        )

    # Whole-home guard for non-lenient actions when allow_whole_home is off.
    if not config.allow_whole_home:
        for res in resolved_list:
            if res.all_home and not _is_resolved_lenient(res):
                return Decision(
                    "ask",
                    "whole-home non-lenient action requires confirmation",
                    ask_kind="which_room",
                    question=(
                        "That would affect the whole house. "
                        "Which room did you mean, or say yes to do the whole house?"
                    ),
                    pending_ops=ops,
                    continue_conversation=True,
                )

    all_read = all(r.act in READ_ONLY_ACTIONS for r in resolved_list)
    any_read = any(r.act in READ_ONLY_ACTIONS for r in resolved_list)
    if any_read and not all_read:
        return Decision(
            "ask",
            "plan mixes read queries and control actions",
            ask_kind="confirm",
            question="Do you want me to check the status or change the devices?",
            pending_ops=ops,
            continue_conversation=True,
        )

    outcome: Outcome = "answer" if all_read else "act"
    if (
        outcome == "act"
        and utterance
        and _TEMPORAL_GUARD_RE.search(utterance)
        and not any(r.when is not None for r in resolved_list)
    ):
        return Decision(
            "ask",
            "utterance contains a schedule/trigger phrase but plan omitted `when`",
            ask_kind="confirm",
            question="When would you like me to run that?",
            pending_ops=ops,
            continue_conversation=True,
        )
    if (
        outcome == "act"
        and utterance
        and _MEDIA_GUARD_RE.search(utterance)
        and any(r.act == "off" and "media_player" in r.kinds for r in resolved_list)
    ):
        return Decision(
            "ask",
            "media playback/volume request mapped to power off",
            ask_kind="confirm",
            question="Do you want to turn the TV off, or just mute or pause it?",
            pending_ops=ops,
            continue_conversation=True,
        )
    if outcome == "act" and (
        clock_ask := _check_climate_clock_ambiguity(ops, resolved_list, utterance)
    ):
        return clock_ask
    skipped = unknown if all_lenient else ()
    notes = tuple(dict.fromkeys(phonetic_notes))
    allow_llm_replies = (
        not skipped
        and not notes
        and (
            outcome == "act"
            or (
                outcome == "answer"
                and len(resolved_list) == 1
                and resolved_list[0].act == "state"
                and resolved_list[0].asked is not None
                and resolved_list[0].shape in (None, "one", "any")
            )
        )
    )
    return Decision(
        outcome,
        "all operations verified",
        ops=tuple(resolved_list),
        ok_reply=ok_reply if allow_llm_replies else None,
        fail_reply=fail_reply if allow_llm_replies else None,
        skipped_unknown=skipped,
        phonetic_notes=notes,
    )


def evaluate(
    output: PlannerOutput,
    tree: HomeTree,
    session: SessionState,
    config: PolicyConfig | None = None,
    *,
    heard_in: str | None = None,
    utterance: str = "",
) -> Decision:
    """Verify a PlannerOutput against HomeTree, SessionState, and safety policies."""
    cfg = config or PolicyConfig()

    if output.lane == "refuse":
        return Decision(
            "refuse",
            "planner refused security-restricted request",
            reply=output.reply
            or "I can't control locks, alarms, or entry doors by voice.",
        )

    if output.lane == "decline":
        return Decision(
            "decline",
            "request is outside home voice assistant scope",
            reply=output.reply
            or "I'm set up for home control and quick questions, so I'll skip that one.",
        )

    if output.lane == "qa":
        qa = output.qa
        if qa is None:
            return Decision("cloud_qa", "qa lane with no inline answer")
        if qa.needs_web or qa.needs_cloud or not qa.answer:
            return Decision(
                "cloud_qa",
                "basic Q&A requires cloud model or web grounding",
                qa_answer=qa.answer,
                ha_data=qa.ha_data,
            )
        return Decision(
            "qa",
            "basic Q&A answered inline",
            qa_answer=qa.answer,
            ha_data=qa.ha_data,
        )

    if output.lane == "clarify":
        if session.pending is None:
            return Decision(
                "decline",
                "clarify lane with no pending plan",
                reply="I didn't catch a home command there.",
            )
        return _evaluate_clarify(output, tree, session.pending, cfg, heard_in)

    # lane == "home"
    return _evaluate_home_ops(
        output.ops,
        unknown=output.unknown,
        ask=output.ask,
        tree=tree,
        config=cfg,
        heard_in=heard_in,
        utterance=utterance,
        session=session,
        ok_reply=output.ok_reply,
        fail_reply=output.fail_reply,
    )
