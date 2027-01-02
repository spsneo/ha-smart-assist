"""Crisp, truthful voice response builder for Smart Assist.

- Control receipts, status queries, timer lists, and local time/weather render
  deterministically in 0 ms with zero LLM tokens.
- Rich multi-sensor summaries (`shape == "summary"`) and basic cloud/web Q&A
  optionally use Tier 2 (`QaProvider`), always falling back cleanly if Tier 2
  is disabled, times out, or errors.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict

from homeassistant.core import HomeAssistant

from .core.home_tree import HomeTree
from .core.policy import ResolvedOp
from .core.schema import PlanUsage
from .executor import EntityOutcome, ExecutionReceipt, StateReading
from .ha_bridge import answer_local_ha_data
from .providers.base import ProviderError
from .providers.qa import QaProvider

_LOGGER = logging.getLogger(__name__)

QA_SYSTEM_PROMPT = (
    "You are Smart Assist, a concise home voice assistant. "
    "Answer in 1 to 2 short spoken sentences. No markdown, no bullet lists, "
    "no links, and no filler. If you are not sure, say so briefly."
)

SENSOR_SUMMARY_PROMPT = (
    "You are Smart Assist, a concise home voice assistant. "
    "Answer the user's question in 1 to 2 short spoken sentences using ONLY the "
    "provided live Home Assistant readings (names, rooms, states, values, units). "
    "Match the user's language (English or Hinglish). Never invent values or devices. "
    "No markdown, no bullet points, no filler."
)

_KIND_PLURAL: dict[str, str] = {
    "light": "lights",
    "fan": "fans",
    "air_purifier": "air purifiers",
    "cover": "curtains",
    "climate": "ACs",
    "media_player": "media players",
    "switch": "switches",
    "vacuum": "vacuums",
    "scene": "scenes",
    "script": "scripts",
}


_KIND_SINGULAR: dict[str, str] = {
    "light": "light",
    "fan": "fan",
    "air_purifier": "air purifier",
    "cover": "curtain",
    "climate": "AC",
    "media_player": "media",
    "switch": "switch",
    "vacuum": "vacuum",
    "scene": "scene",
    "script": "script",
}


def _schedule_cancel_hint(receipt: ExecutionReceipt) -> str:
    if len(receipt.active_schedules) == 1:
        task = receipt.active_schedules[0]
        raw_kinds = task.op.get("kinds")
        if (
            isinstance(raw_kinds, list)
            and len(raw_kinds) == 1
            and isinstance(raw_kinds[0], str)
            and (noun := _KIND_SINGULAR.get(raw_kinds[0]))
        ):
            return f"Say 'cancel the {noun} schedule' to cancel it."
        return "Say 'cancel the schedule' to cancel it."
    return "Say 'cancel all schedules' or name the schedule to cancel it."


def _format_unconfirmed_outcomes(unconfirmed: list[EntityOutcome], tree: HomeTree) -> str:
    if len(unconfirmed) == 1:
        o = unconfirmed[0]
        label = _display_name(o.name, o.room_name, include_room=len(o.name.split()) <= 1)
        state_word = o.detail or "unchanged"
        return f"I sent the command, but {label} still shows {state_word}."
    names = _describe_outcomes_group(unconfirmed, tree)
    return f"I sent the command, but {names} didn't confirm the change yet."


def _format_partial_outcomes(
    op: ResolvedOp, partial: list[EntityOutcome], tree: HomeTree
) -> str:
    target = _describe_outcomes_group(partial, tree)
    if op.act == "climate" and op.mode is not None:
        return f"Set {target} to {op.mode}, but couldn't set the temperature."
    return f"Partially updated {target}."


def _join_names(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _display_name(name: str, room_name: str | None, *, include_room: bool) -> str:
    """Prefix room name when querying across rooms and the device name omits it."""
    if not include_room or not room_name:
        return name
    if room_name.casefold() in name.casefold():
        return name
    return f"{room_name} {name}"


def _is_duplicate_device_name(name: str, tree: HomeTree) -> bool:
    """Return True if more than one exposed device in HomeTree shares `name`."""
    folded = name.casefold()
    return sum(1 for d in tree.devices if d.name.casefold() == folded) > 1


def _describe_outcomes_group(
    outcomes: list[EntityOutcome],
    tree: HomeTree,
) -> str:
    """Group entities by room when all devices of a kind in that room matched."""
    distinct_rooms = {o.room_id for o in outcomes if o.room_id}
    multi_room = len(distinct_rooms) > 1
    by_room_kind: dict[tuple[str | None, str], list[EntityOutcome]] = defaultdict(list)
    for out in outcomes:
        by_room_kind[(out.room_id, out.kind)].append(out)

    labels: list[str] = []
    for (room_id, kind), group in by_room_kind.items():
        if room_id is not None and len(group) > 1:
            all_in_room = tree.devices_matching(room_ids=(room_id,), kinds=(kind,))
            if len(all_in_room) == len(group):
                room_name = group[0].room_name or room_id
                plural = _KIND_PLURAL.get(kind, f"{kind}s")
                labels.append(f"the {room_name} {plural}")
                continue
        labels.extend(
            _display_name(
                o.name,
                o.room_name,
                include_room=(
                    multi_room
                    or len(o.name.split()) <= 1
                    or _is_duplicate_device_name(o.name, tree)
                ),
            )
            for o in group
        )
    return _join_names(labels)


def _format_ok_phrase(
    op: ResolvedOp,
    ok_outcomes: list[EntityOutcome],
    tree: HomeTree,
) -> str:
    target = _describe_outcomes_group(ok_outcomes, tree)
    if op.act == "on":
        if set(op.kinds) == {"cover"}:
            return f"Opened {target}."
        if set(op.kinds) == {"scene", "script"} or set(op.kinds) <= {"scene", "script"}:
            return f"Activated {target}."
        return f"Turned on {target}."
    if op.act == "off":
        if set(op.kinds) == {"cover"}:
            return f"Closed {target}."
        return f"Turned off {target}."
    if op.act == "toggle":
        return f"Toggled {target}."
    if op.act == "brightness" and op.pct is not None:
        return f"Set {target} to {op.pct}%."
    if op.act == "position" and op.pct is not None:
        return f"Set {target} to {op.pct}% open."
    if op.act == "fan_speed" and op.pct is not None:
        return f"Set {target} to {op.pct}%."
    if op.act == "climate":
        if op.temp is not None and op.mode is not None:
            return f"Set {target} to {op.mode} at {op.temp:g}°."
        if op.temp is not None:
            return f"Set {target} to {op.temp:g}°."
        if op.mode is not None:
            return f"Set {target} to {op.mode}."
    if op.act == "media" and op.media is not None:
        if op.media == "vol_set" and op.pct is not None:
            return f"Set {target} volume to {op.pct}%."
        media_verbs = {
            "play": "Playing",
            "pause": "Paused",
            "stop": "Stopped",
            "next": "Skipped to next track on",
            "prev": "Went to previous track on",
            "vol_up": "Turned up the volume on",
            "vol_down": "Turned down the volume on",
            "mute": "Toggled mute on",
        }
        verb = media_verbs.get(op.media, "Updated")
        return f"{verb} {target}."
    return f"Updated {target}."


def _format_already_phrase(
    op: ResolvedOp,
    already_outcomes: list[EntityOutcome],
    tree: HomeTree,
) -> str:
    target = _describe_outcomes_group(already_outcomes, tree)
    verb = "is" if len(already_outcomes) == 1 else "are"
    if op.act == "on":
        state_word = "open" if set(op.kinds) == {"cover"} else "on"
        return f"{target[0].upper()}{target[1:]} {verb} already {state_word}."
    if op.act == "off":
        state_word = "closed" if set(op.kinds) == {"cover"} else "off"
        return f"{target[0].upper()}{target[1:]} {verb} already {state_word}."
    if op.act in ("brightness", "position", "fan_speed") and op.pct is not None:
        return f"{target[0].upper()}{target[1:]} {verb} already at {op.pct}%."
    return f"{target[0].upper()}{target[1:]} {verb} already set."


def _matches_asked(reading: StateReading, asked: str | None) -> bool:
    if reading.unavailable:
        return False
    cur = reading.state.casefold()
    if asked is None:
        return cur in ("on", "open", "unlocked", "home", "playing")
    if asked == "on":
        return cur in (
            "on",
            "playing",
            "cleaning",
            "heat",
            "cool",
            "auto",
            "dry",
            "fan_only",
        )
    if asked == "off":
        return cur in ("off", "idle", "standby", "docked")
    if asked == "open":
        return cur == "open" or (reading.position is not None and reading.position > 0)
    if asked == "closed":
        return cur == "closed" or (reading.position is not None and reading.position == 0)
    return cur == asked


def matched_state_targets(
    receipt: ExecutionReceipt,
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Return (entity_ids, rooms) of matching/active readings on a state query.

    Used to store surgical follow-up memory so "Is any AC on?" -> "Turn it off"
    targets only the AC that was actually on rather than every AC in the house.
    """
    if not receipt.readings or not receipt.ops or receipt.ops[0].act != "state":
        return None
    asked = receipt.ops[0].asked
    matched = [
        r for r in receipt.readings if not r.unavailable and _matches_asked(r, asked)
    ]
    if not matched:
        return None
    eids = tuple(dict.fromkeys(r.entity_id for r in matched))
    rooms = tuple(dict.fromkeys(r.room_id for r in matched if r.room_id))
    return eids, rooms


def _format_single_reading(r: StateReading, *, include_room: bool = False) -> str:
    label = _display_name(r.name, r.room_name, include_room=include_room)
    if r.unavailable:
        return f"{label} is unavailable"
    if r.kind == "cover" and r.position is not None and 0 < r.position < 100:
        return f"{label} is {r.position}% open"
    if r.kind == "climate" and r.temperature is not None and r.state != "off":
        return f"{label} is {r.state} at {r.temperature:g}°"
    if r.unit:
        return f"{label} is {r.state} {r.unit}"
    return f"{label} is {r.state}"


def _clean_speech(text: str) -> str:
    return " ".join(text.split())


def _plural_kind(kind: str) -> str:
    return _KIND_PLURAL.get(kind, f"{kind.replace('_', ' ')}s")


def _scope_label(op: ResolvedOp, tree: HomeTree) -> str | None:
    """Return a natural scope label like 'Master Bedroom lights' when unambiguous."""
    if len(op.kinds) != 1:
        return None
    plural = _plural_kind(op.kinds[0])
    if len(op.rooms) == 1:
        rm = tree.resolve_room(op.rooms[0])
        if rm is not None:
            return f"{rm.name} {plural}"
    if op.all_home:
        return plural
    return None


def _format_unavailable_readings(
    unavail: list[StateReading],
    *,
    all_targets: bool = False,
) -> str:
    """Concise voice summary for unavailable devices (summarizes 3+ cleanly)."""
    if not unavail:
        return ""
    if len(unavail) == 1:
        return (
            f"{unavail[0].name} is currently unavailable."
            if all_targets
            else f"{unavail[0].name} is unavailable."
        )
    if len(unavail) == 2:
        names = _join_names([r.name for r in unavail])
        return (
            f"{names} are currently unavailable."
            if all_targets
            else f"{names} are unavailable."
        )
    rooms = {r.room_name for r in unavail if r.room_name}
    kinds = {r.kind for r in unavail}
    prefix = "All " if all_targets else ""
    if len(rooms) == 1 and len(kinds) == 1:
        room = next(iter(rooms))
        plural = _plural_kind(next(iter(kinds)))
        return f"{prefix}{len(unavail)} {room} {plural} are unavailable."
    if len(kinds) == 1:
        plural = _plural_kind(next(iter(kinds)))
        return f"{prefix}{len(unavail)} {plural} are unavailable."
    return f"{prefix}{len(unavail)} devices are unavailable."


def _format_unavailable_outcomes(unreach: list[EntityOutcome]) -> str:
    if not unreach:
        return ""
    if len(unreach) <= 2:
        names = _join_names([o.name for o in unreach])
        verb = "is" if len(unreach) == 1 else "are"
        return f"{names} {verb} unavailable."
    rooms = {o.room_name for o in unreach if o.room_name}
    kinds = {o.kind for o in unreach}
    if len(rooms) == 1 and len(kinds) == 1:
        room = next(iter(rooms))
        plural = _plural_kind(next(iter(kinds)))
        return f"{len(unreach)} {room} {plural} are unavailable."
    if len(kinds) == 1:
        return f"{len(unreach)} {_plural_kind(next(iter(kinds)))} are unavailable."
    return f"{len(unreach)} devices are unavailable."


def _infer_shape(
    op: ResolvedOp,
    readings: list[StateReading],
    utterance: str,
) -> str:
    if op.shape is not None:
        return op.shape
    low = utterance.strip().casefold()
    if low.startswith(("which ", "what ")):
        return "which"
    if low.startswith("how many "):
        return "how_many"
    return "one" if len(readings) == 1 else "any"


def _format_state_query(
    op: ResolvedOp,
    readings: list[StateReading],
    tree: HomeTree,
    *,
    utterance: str = "",
) -> tuple[str, bool]:
    """Format a deterministic state-query answer and whether to keep mic open."""
    if not readings:
        return "I couldn't find any exposed devices matching that.", False

    unavail = [r for r in readings if r.unavailable]
    avail = [r for r in readings if not r.unavailable]
    shape = _infer_shape(op, readings, utterance)
    asked = op.asked
    scope = _scope_label(op, tree)
    distinct_rooms = {r.room_id for r in readings if r.room_id}
    multi_room = op.all_home or len(distinct_rooms) > 1

    def _r_label(r: StateReading) -> str:
        return _display_name(
            r.name,
            r.room_name,
            include_room=multi_room or len(r.name.split()) <= 1,
        )

    if not avail:
        return _format_unavailable_readings(unavail, all_targets=True), False

    if shape == "one" or len(readings) == 1:
        r = readings[0]
        label = _r_label(r)
        if r.unavailable:
            return f"{label} is currently unavailable.", False
        if r.kind == "cover" and r.position is not None and 0 < r.position < 100:
            return f"{label} is {r.position}% open.", False
        if asked:
            yes = _matches_asked(r, asked)
            prefix = "Yes" if yes else "No"
            if (
                r.kind == "cover"
                and r.position is not None
                and not yes
                and r.position > 0
            ):
                return f"{prefix}, {label} is {r.position}% open.", False
            return f"{prefix}, {label} is {r.state}.", yes and asked in ("on", "open")
        inc_room = multi_room or len(r.name.split()) <= 1
        return (
            f"{_format_single_reading(r, include_room=inc_room)}.",
            r.state in ("on", "open"),
        )

    matching = [r for r in avail if _matches_asked(r, asked)]
    state_word = asked or "on"
    unavail_note = _format_unavailable_readings(unavail)
    target_ref = f"the {scope}" if scope else "them"

    if shape == "how_many":
        count = len(matching)
        reply = f"{count} {'is' if count == 1 else 'are'} {state_word}."
        if unavail_note:
            reply += f" {unavail_note}"
        return reply, count > 0 and state_word in ("on", "open")

    if shape in ("which", "list"):
        if not matching:
            reply = f"None of {target_ref} are {state_word}."
            if unavail_note:
                reply += f" {unavail_note}"
            return reply, False
        names = _join_names([_r_label(r) for r in matching])
        verb = "is" if len(matching) == 1 else "are"
        reply = f"{names} {verb} {state_word}."
        if unavail_note:
            reply += f" {unavail_note}"
        return reply, state_word in ("on", "open")

    if shape == "all":
        if len(matching) == len(avail) and not unavail:
            return f"Yes, all {len(avail)} are {state_word}.", state_word in (
                "on",
                "open",
            )
        if not matching:
            reply = f"No, none of {target_ref} are {state_word}."
            if unavail_note:
                reply += f" {unavail_note}"
            return reply, False
        names = _join_names([_r_label(r) for r in matching])
        verb = "is" if len(matching) == 1 else "are"
        reply = f"Not all — only {names} {verb} {state_word}."
        if unavail_note:
            reply += f" {unavail_note}"
        return reply, state_word in ("on", "open")

    # shape == "any"
    if not matching:
        if unavail_note:
            reachable_ref = f"the reachable {scope}" if scope else "the reachable ones"
            return (
                f"No, none of {reachable_ref} are {state_word}. {unavail_note}",
                False,
            )
        return f"No, none of {target_ref} are {state_word}.", False
    names = _join_names([_r_label(r) for r in matching])
    verb = "is" if len(matching) == 1 else "are"
    reply = f"Yes, {names} {verb} {state_word}."
    if unavail_note:
        reply += f" {unavail_note}"
    return reply, state_word in ("on", "open")


def _format_sensors_deterministic(readings: list[StateReading]) -> str:
    if not readings:
        return "I couldn't find any exposed sensors for that."
    avail = [r for r in readings if not r.unavailable]
    unavail = [r for r in readings if r.unavailable]
    if not avail:
        return f"{_join_names([r.name for r in unavail])} currently unavailable."
    items = [_format_single_reading(r) for r in avail[:6]]
    reply = _join_names(items) + "."
    if len(avail) > 6:
        reply += f" Plus {len(avail) - 6} more sensors."
    if unavail:
        reply += f" {_join_names([r.name for r in unavail[:3]])} unavailable."
    return reply


async def async_respond_receipt(
    receipt: ExecutionReceipt,
    tree: HomeTree,
    *,
    utterance: str = "",
    qa: QaProvider | None = None,
    ok_reply: str | None = None,
    fail_reply: str | None = None,
) -> tuple[str, bool, PlanUsage]:
    """Turn an ExecutionReceipt into spoken text, continue flag, and Tier 2 usage."""
    usage = PlanUsage()
    parts: list[str] = []
    continue_conv = False

    if receipt.schedules_disabled:
        return (
            "Voice scheduling is disabled in Smart Assist options.",
            False,
            usage,
        )

    # 1. Schedule listing / cancellation
    if any(op.act == "list_timers" for op in receipt.ops):
        if not receipt.active_schedules:
            return "You have no active schedules.", False, usage
        items = [s.summary for s in receipt.active_schedules]
        count = len(items)
        label = "schedule" if count == 1 else "schedules"
        hint = _schedule_cancel_hint(receipt)
        return (
            f"You have {count} active {label}: {'; '.join(items)}. {hint}",
            False,
            usage,
        )

    if any(op.act == "cancel_timer" for op in receipt.ops):
        if receipt.cancel_ambiguous:
            items = [s.summary for s in receipt.active_schedules]
            return (
                f"You have {len(items)} active schedules: {'; '.join(items)}. "
                "Which one should I cancel, or say cancel all?",
                True,
                usage,
            )
        if not receipt.cancelled_schedules:
            return "There are no matching active schedules to cancel.", False, usage
        if len(receipt.cancelled_schedules) == 1:
            return f"Cancelled: {receipt.cancelled_schedules[0].summary}.", False, usage
        return f"Cancelled {len(receipt.cancelled_schedules)} schedules.", False, usage

    # 2. Read-only queries (state or sensors)
    if (
        receipt.ops
        and all(op.act in ("state", "sensors") for op in receipt.ops)
        and not receipt.outcomes
        and not receipt.scheduled
    ):
        first_op = receipt.ops[0]
        if first_op.act == "sensors":
            if first_op.shape == "summary" and qa is not None and receipt.readings:
                sensor_payload = json.dumps(
                    {
                        "question": utterance,
                        "readings": [
                            {
                                "name": r.name,
                                "room": r.room_name,
                                "metric": r.metric,
                                "value": r.state,
                                "unit": r.unit,
                                "unavailable": r.unavailable,
                            }
                            for r in receipt.readings
                        ],
                    },
                    ensure_ascii=False,
                )
                try:
                    qa_reply = await qa.answer(
                        SENSOR_SUMMARY_PROMPT,
                        sensor_payload,
                        web_search=False,
                    )
                    if qa_reply.text:
                        return _clean_speech(qa_reply.text), False, qa_reply.usage
                except ProviderError as err:
                    _LOGGER.warning(
                        "Sensor summary failed, falling back to deterministic: %s",
                        err,
                    )
            return _format_sensors_deterministic(list(receipt.readings)), False, usage

        # Try 1st-call yes/no replies for clean reachable state checks (0 extra calls).
        if not receipt.skipped_unknown and receipt.readings and first_op.asked:
            unavail = [r for r in receipt.readings if r.unavailable]
            if not unavail:
                if len(receipt.readings) == 1:
                    r0 = receipt.readings[0]
                    partial_cover = (
                        r0.kind == "cover"
                        and r0.position is not None
                        and 0 < r0.position < 100
                    )
                    if not partial_cover:
                        yes = _matches_asked(r0, first_op.asked)
                        chosen = ok_reply if yes else fail_reply
                        if chosen and chosen.strip():
                            cont_single = yes and first_op.asked in ("on", "open")
                            return _clean_speech(chosen), cont_single, usage
                elif (
                    _infer_shape(first_op, list(receipt.readings), utterance) == "any"
                    and not any(
                        _matches_asked(r, first_op.asked) for r in receipt.readings
                    )
                    and fail_reply
                    and fail_reply.strip()
                ):
                    return _clean_speech(fail_reply), False, usage

        # Fallback: compute deterministic answer (and continue_conversation flag),
        # optionally polishing multi-device/open-ended state answers via grounded LLM.
        det_reply, cont = _format_state_query(
            first_op, list(receipt.readings), tree, utterance=utterance
        )
        if qa is not None and receipt.readings and not receipt.skipped_unknown:
            state_payload = json.dumps(
                {
                    "question": utterance,
                    "readings": [
                        {
                            "name": _display_name(r.name, r.room_name, include_room=True),
                            "room": r.room_name,
                            "kind": r.kind,
                            "state": r.state,
                            **(
                                {"position_pct": r.position}
                                if r.position is not None
                                else {}
                            ),
                            **(
                                {"temperature": r.temperature}
                                if r.temperature is not None
                                else {}
                            ),
                            **(
                                {"brightness_pct": r.brightness_pct}
                                if r.brightness_pct is not None
                                else {}
                            ),
                            "unavailable": r.unavailable,
                        }
                        for r in receipt.readings
                    ],
                },
                ensure_ascii=False,
            )
            try:
                qa_reply = await qa.answer(
                    SENSOR_SUMMARY_PROMPT,
                    state_payload,
                    web_search=False,
                )
                if qa_reply.text:
                    return _clean_speech(qa_reply.text), cont, qa_reply.usage
            except ProviderError as err:
                _LOGGER.warning(
                    "Grounded state summary failed, using deterministic fallback: %s",
                    err,
                )

        if receipt.skipped_unknown:
            det_reply += f" I didn't find {_join_names(list(receipt.skipped_unknown))}."
        return _clean_speech(det_reply), cont, usage

    # 3. Control actions & scheduled tasks
    # Use Tier 1's natural ok_reply / fail_reply ONLY when the factual receipt is
    # cleanly ok (at least one entity changed and any others were already in the
    # desired state, with zero failures/unreachable/unconfirmed/skipped unknowns)
    # or all-failed, so Smart Assist stays crisp while never misreporting reality.
    if (
        not receipt.skipped_unknown
        and not receipt.errors
        and not receipt.cancel_ambiguous
        and not receipt.schedules_disabled
    ):
        clean_ok = (
            bool(receipt.outcomes)
            and any(o.status == "ok" for o in receipt.outcomes)
            and all(o.status in ("ok", "already") for o in receipt.outcomes)
        ) or (not receipt.outcomes and bool(receipt.scheduled))
        clean_fail = (
            bool(receipt.outcomes)
            and not receipt.scheduled
            and all(o.status in ("failed", "unreachable") for o in receipt.outcomes)
        )
        if clean_ok and ok_reply and ok_reply.strip():
            return _clean_speech(ok_reply), False, usage
        if clean_fail and fail_reply and fail_reply.strip():
            return _clean_speech(fail_reply), False, usage

    for idx, op in enumerate(receipt.ops):
        op_outs = [o for o in receipt.outcomes if o.op_index == idx]
        ok_outs = [o for o in op_outs if o.status == "ok"]
        already_outs = [o for o in op_outs if o.status == "already"]
        partial_outs = [o for o in op_outs if o.status == "partial"]
        unconfirmed_outs = [o for o in op_outs if o.status == "unconfirmed"]
        unreach_outs = [o for o in op_outs if o.status == "unreachable"]
        fail_outs = [o for o in op_outs if o.status == "failed"]

        has_problems = bool(partial_outs or unconfirmed_outs or unreach_outs or fail_outs)
        if ok_outs and already_outs and not has_problems:
            parts.append(_format_ok_phrase(op, ok_outs + already_outs, tree))
        else:
            if ok_outs:
                parts.append(_format_ok_phrase(op, ok_outs, tree))
            if already_outs:
                parts.append(_format_already_phrase(op, already_outs, tree))
        if partial_outs:
            parts.append(_format_partial_outcomes(op, partial_outs, tree))
        if unconfirmed_outs:
            parts.append(_format_unconfirmed_outcomes(unconfirmed_outs, tree))
        if unreach_outs:
            parts.append(_format_unavailable_outcomes(unreach_outs))
        if fail_outs:
            names = _join_names([o.name for o in fail_outs])
            parts.append(f"Couldn't update {names}.")

    for task in receipt.scheduled:
        parts.append(f"Scheduled: {task.summary}.")

    if receipt.skipped_unknown:
        skipped = _join_names(list(receipt.skipped_unknown))
        parts.append(f"I didn't find {skipped}, so I skipped it.")

    if receipt.errors:
        parts.append(receipt.errors[0] + ".")

    if not parts:
        return "Done.", False, usage

    return _clean_speech(" ".join(parts)), continue_conv, usage


async def async_respond_cloud_qa(
    hass: HomeAssistant,
    utterance: str,
    *,
    ha_data: str | None = None,
    fallback_answer: str | None = None,
    qa: QaProvider | None = None,
    web_search: bool = True,
) -> tuple[str, PlanUsage]:
    """Answer basic Q&A via instant local HA data or optional Tier 2 cloud provider."""
    if ha_data in ("time", "weather"):
        return answer_local_ha_data(hass, ha_data), PlanUsage()

    if qa is not None:
        try:
            qa_reply = await qa.answer(
                QA_SYSTEM_PROMPT,
                utterance,
                web_search=web_search,
            )
            if qa_reply.text:
                return qa_reply.text, qa_reply.usage
        except ProviderError as err:
            _LOGGER.warning("Tier 2 Q&A failed: %s", err)

    if fallback_answer:
        return fallback_answer, PlanUsage()

    if qa is None:
        return (
            "I don't have a cloud Q&A model enabled to look that up right now.",
            PlanUsage(),
        )
    return "I couldn't reach the Q&A service right now. Please try again.", PlanUsage()
