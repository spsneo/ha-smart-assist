"""Tier 0: Conservative <2 ms deterministic fast-path + Personal Phrase Cache.

Golden rule: Tier 0 NEVER guesses. On any compound clause, modifier, Hinglish
idiom not yet learned, typo, or ambiguity, it returns None and lets Tier 1 handle
it with <2 ms overhead.
"""

from __future__ import annotations

import re

from .home_tree import HomeTree
from .schema import ActionKind, ClarifySpec, MatchQuality, PlannedOp, PlannerOutput
from .session import PhraseCache, SessionState, normalize_utterance

_CONFIRM_WORDS: frozenset[str] = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "ok",
        "okay",
        "go ahead",
        "do it",
        "proceed",
        "schedule",
        "schedule it",
    }
)
_CANCEL_WORDS: frozenset[str] = frozenset(
    {"no", "nope", "nah", "cancel", "never mind", "nevermind", "stop", "forget it"}
)

# Clauses that disqualify exact-pattern Tier 0 so Tier 1 handles full semantics.
_DISQUALIFY_RE = re.compile(
    r"\b(?:and|or|except|but|apart|without|after|for|at|when|if|until|all|every|percent|"
    r"halfway|half|dim|brighter|dimmer|warm|cool|degrees)\b|\d",
    re.IGNORECASE,
)

_ACTION_PREFIXES: tuple[tuple[str, ActionKind], ...] = (
    ("please turn on ", "on"),
    ("please turn off ", "off"),
    ("please switch on ", "on"),
    ("please switch off ", "off"),
    ("turn on ", "on"),
    ("turn off ", "off"),
    ("switch on ", "on"),
    ("switch off ", "off"),
    ("open ", "on"),
    ("close ", "off"),
    ("toggle ", "toggle"),
)

_STATE_RE = re.compile(
    r"^(?:is|are)\s+(?:the\s+)?(?P<target>.+?)\s+(?P<state>on|off|open|closed|locked|unlocked)$"
)

_KIND_SYNONYMS: dict[str, str] = {
    "light": "light",
    "lights": "light",
    "fan": "fan",
    "fans": "fan",
    "purifier": "air_purifier",
    "air purifier": "air_purifier",
    "curtain": "cover",
    "curtains": "cover",
    "blind": "cover",
    "blinds": "cover",
    "shade": "cover",
    "shades": "cover",
    "ac": "climate",
    "air conditioner": "climate",
    "heater": "climate",
    "thermostat": "climate",
}


def try_fast_path(
    utterance: str,
    tree: HomeTree,
    session: SessionState,
    *,
    phrase_cache: PhraseCache | None = None,
    heard_in: str | None = None,
) -> PlannerOutput | None:
    """Attempt a <2 ms deterministic resolution, or return None to invoke Tier 1."""
    norm = normalize_utterance(utterance)
    if not norm:
        return None

    # 1. Trivial replies to an active pending clarification.
    if session.pending is not None:
        if norm in _CONFIRM_WORDS:
            return PlannerOutput(lane="clarify", clarify=ClarifySpec(res="confirm"))
        if norm in _CANCEL_WORDS:
            return PlannerOutput(lane="clarify", clarify=ClarifySpec(res="cancel"))
        return None

    # 2. Personal Phrase Cache (learned household phrases, incl. Hinglish).
    if phrase_cache is not None and (
        entry := phrase_cache.lookup_entry(tree.fingerprint, heard_in, norm, tree=tree)
    ):
        return PlannerOutput(
            lane="home",
            ops=entry.ops,
            ok_reply=entry.ok_reply,
            fail_reply=entry.fail_reply,
        )

    # 3. Exact, unambiguous single-action / single-state English commands.
    if _DISQUALIFY_RE.search(norm):
        return None

    if state_match := _STATE_RE.match(norm):
        target = state_match.group("target").strip()
        asked = state_match.group("state")
        return _match_target(target, "state", tree, asked=asked)

    for prefix, act in _ACTION_PREFIXES:
        if norm.startswith(prefix):
            target = norm[len(prefix) :].removeprefix("the ").strip()
            if target:
                return _match_target(target, act, tree)
    return None


def _match_target(
    target: str,
    act: ActionKind,
    tree: HomeTree,
    *,
    asked: str | None = None,
) -> PlannerOutput | None:
    """Match target strictly against unique entity name/alias or exact room + kind."""
    # Exact unique device match.
    device_hits = [
        d
        for d in tree.devices
        if any(normalize_utterance(name) == target for name in d.all_names)
    ]
    if len(device_hits) == 1:
        dev = device_hits[0]
        match_kind: MatchQuality = (
            "exact" if normalize_utterance(dev.name) == target else "alias"
        )
        return PlannerOutput(
            lane="home",
            ops=(
                PlannedOp(
                    act=act,
                    ids=(dev.handle,),
                    shape="one" if act == "state" else None,
                    asked=asked if act == "state" else None,  # type: ignore[arg-type]
                    match=match_kind,
                ),
            ),
        )
    if len(device_hits) > 1:
        # Ambiguous name — let Tier 1 / Policy ask which device.
        return None

    # Exact "<room> <kind>" or "<kind> in [the] <room>" match.
    room_map: dict[str, tuple[str, MatchQuality]] = {}
    for rm in tree.rooms:
        for idx, name in enumerate(rm.all_names):
            key = normalize_utterance(name)
            if key not in room_map:
                room_map[key] = (rm.handle, "exact" if idx == 0 else "alias")

    for kind_word, kind in _KIND_SYNONYMS.items():
        room_phrase: str | None = None
        if target.endswith(" " + kind_word):
            room_phrase = target[: -len(kind_word) - 1].strip()
        elif target.startswith(kind_word + " in "):
            room_phrase = target[len(kind_word) + 4 :].removeprefix("the ").strip()
        if room_phrase and room_phrase in room_map:
            room_handle, match_kind = room_map[room_phrase]
            room_obj = tree.resolve_room(room_handle)
            if room_obj is None:
                continue
            devs = tree.devices_matching(room_ids=(room_obj.id,), kinds=(kind,))
            if not devs:
                return None
            return PlannerOutput(
                lane="home",
                ops=(
                    PlannedOp(
                        act=act,
                        rooms=(room_handle,),
                        kinds=(kind,),
                        shape="any" if act == "state" else None,
                        asked=asked if act == "state" else None,  # type: ignore[arg-type]
                        match=match_kind,
                    ),
                ),
            )
    return None
