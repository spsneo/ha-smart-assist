"""Compact PlannerOutput dataclasses, JSON Schema, and strict parser.

The JSON Schema is intentionally flat (no $ref/oneOf recursion) so GGUF grammar
compilers (Ollama / llama-server), Gemini Interactions API, and Claude all enforce
it cleanly with minimal output tokens.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

type Lane = Literal["home", "clarify", "qa", "decline", "refuse"]
type ActionKind = Literal[
    "on",
    "off",
    "toggle",
    "brightness",
    "position",
    "fan_speed",
    "climate",
    "media",
    "state",
    "sensors",
    "list_timers",
    "cancel_timer",
]
type MatchQuality = Literal["exact", "alias", "phonetic", "heard_in", "memory"]
type ScheduleKind = Literal["delay", "at", "duration", "on_state"]
type AskKind = Literal["which_device", "which_room", "which_kind", "confirm"]
type ClarifyResolution = Literal["confirm", "cancel", "pick", "modify"]
type QueryShape = Literal["one", "any", "all", "which", "how_many", "list", "summary"]
type AskedState = Literal["on", "off", "open", "closed", "locked", "unlocked"]

LANES: tuple[str, ...] = ("home", "clarify", "qa", "decline", "refuse")
ACTIONS: tuple[str, ...] = (
    "on",
    "off",
    "toggle",
    "brightness",
    "position",
    "fan_speed",
    "climate",
    "media",
    "state",
    "sensors",
    "list_timers",
    "cancel_timer",
)
MATCH_QUALITIES: tuple[str, ...] = ("exact", "alias", "phonetic", "heard_in", "memory")
SCHEDULE_KINDS: tuple[str, ...] = ("delay", "at", "duration", "on_state")
ASK_KINDS: tuple[str, ...] = ("which_device", "which_room", "which_kind", "confirm")
CLARIFY_RESOLUTIONS: tuple[str, ...] = ("confirm", "cancel", "pick", "modify")
QUERY_SHAPES: tuple[str, ...] = (
    "one",
    "any",
    "all",
    "which",
    "how_many",
    "list",
    "summary",
)
ASKED_STATES: tuple[str, ...] = ("on", "off", "open", "closed", "locked", "unlocked")
METRICS: tuple[str, ...] = (
    "air_quality",
    "temperature",
    "humidity",
    "energy",
    "openings",
    "presence",
    "weather",
)
HVAC_MODES: tuple[str, ...] = ("cool", "heat", "auto", "dry", "fan_only", "off")
MEDIA_ACTIONS: tuple[str, ...] = (
    "play",
    "pause",
    "stop",
    "next",
    "prev",
    "vol_up",
    "vol_down",
    "vol_set",
    "mute",
)
HA_DATA_KINDS: tuple[str, ...] = ("weather", "time")
DEVICE_KINDS: tuple[str, ...] = (
    "light",
    "fan",
    "air_purifier",
    "cover",
    "climate",
    "media_player",
    "switch",
    "vacuum",
    "scene",
    "script",
)


class SchemaError(ValueError):
    """Raised when a model's output does not match PlannerOutput."""


@dataclass(frozen=True, slots=True)
class WhenSpec:
    kind: ScheduleKind
    sec: int | None = None
    at: str | None = None
    entity: str | None = None
    to: str | None = None


@dataclass(frozen=True, slots=True)
class PlannedOp:
    act: ActionKind
    ids: tuple[str, ...] = ()
    rooms: tuple[str, ...] = ()
    floors: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()
    all_home: bool = False
    metric: str | None = None
    excl_rooms: tuple[str, ...] = ()
    excl_ids: tuple[str, ...] = ()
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
class AskSpec:
    kind: AskKind
    question: str
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClarifySpec:
    res: ClarifyResolution
    picked: str | None = None


@dataclass(frozen=True, slots=True)
class QaSpec:
    answer: str | None = None
    needs_web: bool = False
    needs_cloud: bool = False
    ha_data: str | None = None


@dataclass(frozen=True, slots=True)
class PlannerOutput:
    lane: Lane
    ops: tuple[PlannedOp, ...] = ()
    unknown: tuple[str, ...] = ()
    ask: AskSpec | None = None
    clarify: ClarifySpec | None = None
    qa: QaSpec | None = None
    reply: str | None = None
    ok_reply: str | None = None
    fail_reply: str | None = None


@dataclass(frozen=True, slots=True)
class PlanUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0


@dataclass(frozen=True, slots=True)
class PlannerResponse:
    output: PlannerOutput
    usage: PlanUsage = field(default_factory=PlanUsage)
    model: str | None = None
    latency_ms: float = 0.0
    raw_text: str = ""


# Flat JSON schema compatible with Ollama/llama-server GBNF, Gemini, and Claude.
PLANNER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["lane"],
    "properties": {
        "lane": {"type": "string", "enum": list(LANES)},
        "ops": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["act"],
                "properties": {
                    "act": {"type": "string", "enum": list(ACTIONS)},
                    "ids": {"type": "array", "items": {"type": "string"}},
                    "rooms": {"type": "array", "items": {"type": "string"}},
                    "floors": {"type": "array", "items": {"type": "string"}},
                    "kinds": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(DEVICE_KINDS)},
                    },
                    "all_home": {"type": "boolean"},
                    "metric": {"type": "string", "enum": list(METRICS)},
                    "excl_rooms": {"type": "array", "items": {"type": "string"}},
                    "excl_ids": {"type": "array", "items": {"type": "string"}},
                    "pct": {"type": "integer"},
                    "temp": {"type": "number"},
                    "mode": {"type": "string", "enum": list(HVAC_MODES)},
                    "media": {"type": "string", "enum": list(MEDIA_ACTIONS)},
                    "when": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["kind"],
                        "properties": {
                            "kind": {"type": "string", "enum": list(SCHEDULE_KINDS)},
                            "sec": {"type": "integer"},
                            "at": {"type": "string"},
                            "entity": {"type": "string"},
                            "to": {"type": "string"},
                        },
                    },
                    "shape": {"type": "string", "enum": list(QUERY_SHAPES)},
                    "asked": {"type": "string", "enum": list(ASKED_STATES)},
                    "timer_id": {"type": "string"},
                    "match": {"type": "string", "enum": list(MATCH_QUALITIES)},
                },
            },
        },
        "unknown": {"type": "array", "items": {"type": "string"}},
        "ask": {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "question"],
            "properties": {
                "kind": {"type": "string", "enum": list(ASK_KINDS)},
                "question": {"type": "string"},
                "candidates": {"type": "array", "items": {"type": "string"}},
            },
        },
        "clarify": {
            "type": "object",
            "additionalProperties": False,
            "required": ["res"],
            "properties": {
                "res": {"type": "string", "enum": list(CLARIFY_RESOLUTIONS)},
                "picked": {"type": "string"},
            },
        },
        "qa": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "answer": {"type": "string"},
                "needs_web": {"type": "boolean"},
                "needs_cloud": {"type": "boolean"},
                "ha_data": {"type": "string", "enum": list(HA_DATA_KINDS)},
            },
        },
        "reply": {"type": "string"},
        "ok_reply": {"type": "string"},
        "fail_reply": {"type": "string"},
    },
}

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise SchemaError(f"Expected list[str], got {type(value).__name__}")
    return tuple(v.strip() for v in value if v.strip())


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise SchemaError(f"Expected str or null, got {type(value).__name__}")
    cleaned = value.strip()
    return cleaned or None


def _opt_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaError(f"Expected int or null, got {type(value).__name__}")
    return value


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SchemaError(f"Expected number or null, got {type(value).__name__}")
    return float(value)


def _parse_when(raw: Any) -> WhenSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise SchemaError("when must be an object")
    kind = raw.get("kind")
    if kind not in SCHEDULE_KINDS:
        raise SchemaError(f"Invalid when.kind: {kind!r}")
    sec = _opt_int(raw.get("sec"))
    at = _opt_str(raw.get("at"))
    entity = _opt_str(raw.get("entity"))
    to = _opt_str(raw.get("to"))
    # Strict JSON-schema backends sometimes materialize an all-null `when` stub.
    if sec is None and at is None and entity is None and to is None:
        return None
    return WhenSpec(
        kind=cast(ScheduleKind, kind),
        sec=sec,
        at=at,
        entity=entity,
        to=to,
    )


def _parse_op(raw: Any) -> PlannedOp:
    if not isinstance(raw, Mapping):
        raise SchemaError("Each op must be an object")
    act = raw.get("act")
    if act not in ACTIONS:
        raise SchemaError(f"Invalid op.act: {act!r}")
    match = raw.get("match", "exact") or "exact"
    if match not in MATCH_QUALITIES:
        raise SchemaError(f"Invalid op.match: {match!r}")
    shape = _opt_str(raw.get("shape"))
    if shape is not None and shape not in QUERY_SHAPES:
        raise SchemaError(f"Invalid op.shape: {shape!r}")
    asked = _opt_str(raw.get("asked"))
    if asked is not None and asked not in ASKED_STATES:
        raise SchemaError(f"Invalid op.asked: {asked!r}")
    metric = _opt_str(raw.get("metric"))
    if metric is not None and metric not in METRICS:
        raise SchemaError(f"Invalid op.metric: {metric!r}")
    mode = _opt_str(raw.get("mode"))
    if mode is not None and mode not in HVAC_MODES:
        raise SchemaError(f"Invalid op.mode: {mode!r}")
    media = _opt_str(raw.get("media"))
    if media is not None and media not in MEDIA_ACTIONS:
        raise SchemaError(f"Invalid op.media: {media!r}")
    all_home = raw.get("all_home", False)
    if not isinstance(all_home, bool):
        raise SchemaError("op.all_home must be bool")

    return PlannedOp(
        act=cast(ActionKind, act),
        ids=_str_tuple(raw.get("ids")),
        rooms=_str_tuple(raw.get("rooms")),
        floors=_str_tuple(raw.get("floors")),
        kinds=_str_tuple(raw.get("kinds")),
        all_home=all_home,
        metric=metric,
        excl_rooms=_str_tuple(raw.get("excl_rooms")),
        excl_ids=_str_tuple(raw.get("excl_ids")),
        pct=_opt_int(raw.get("pct")),
        temp=_opt_float(raw.get("temp")),
        mode=mode,
        media=media,
        shape=cast(QueryShape | None, shape),
        asked=cast(AskedState | None, asked),
        when=_parse_when(raw.get("when")),
        timer_id=_opt_str(raw.get("timer_id")),
        match=cast(MatchQuality, match),
    )


def parse_planner_output(raw: str | Mapping[str, Any]) -> PlannerOutput:
    """Parse and strictly validate a JSON string or mapping into PlannerOutput."""
    if isinstance(raw, str):
        text = raw.strip()
        if fence := _FENCE_RE.match(text):
            text = fence.group(1)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as err:
            raise SchemaError(f"Invalid JSON: {err}") from err
    else:
        data = raw

    if not isinstance(data, Mapping):
        raise SchemaError("PlannerOutput must be a JSON object")

    lane = data.get("lane")
    if lane not in LANES:
        raise SchemaError(f"Invalid lane: {lane!r}")

    raw_ops = data.get("ops")
    ops: tuple[PlannedOp, ...] = ()
    if raw_ops is not None:
        if not isinstance(raw_ops, list):
            raise SchemaError("ops must be a list")
        ops = tuple(_parse_op(item) for item in raw_ops)

    ask: AskSpec | None = None
    if (raw_ask := data.get("ask")) is not None:
        if not isinstance(raw_ask, Mapping):
            raise SchemaError("ask must be an object")
        ak = raw_ask.get("kind")
        aq = _opt_str(raw_ask.get("question"))
        if ak not in ASK_KINDS or aq is None:
            raise SchemaError("ask requires valid kind and non-empty question")
        ask = AskSpec(
            kind=cast(AskKind, ak),
            question=aq,
            candidates=_str_tuple(raw_ask.get("candidates")),
        )

    clarify: ClarifySpec | None = None
    if (raw_clarify := data.get("clarify")) is not None:
        if not isinstance(raw_clarify, Mapping):
            raise SchemaError("clarify must be an object")
        res = raw_clarify.get("res")
        if res not in CLARIFY_RESOLUTIONS:
            raise SchemaError(f"Invalid clarify.res: {res!r}")
        clarify = ClarifySpec(
            res=cast(ClarifyResolution, res),
            picked=_opt_str(raw_clarify.get("picked")),
        )

    qa: QaSpec | None = None
    if (raw_qa := data.get("qa")) is not None:
        if not isinstance(raw_qa, Mapping):
            raise SchemaError("qa must be an object")
        ha_data = _opt_str(raw_qa.get("ha_data"))
        if ha_data is not None and ha_data not in HA_DATA_KINDS:
            raise SchemaError(f"Invalid qa.ha_data: {ha_data!r}")
        needs_web = raw_qa.get("needs_web", False)
        needs_cloud = raw_qa.get("needs_cloud", False)
        if not isinstance(needs_web, bool) or not isinstance(needs_cloud, bool):
            raise SchemaError("qa.needs_web and qa.needs_cloud must be bool")
        qa = QaSpec(
            answer=_opt_str(raw_qa.get("answer")),
            needs_web=needs_web,
            needs_cloud=needs_cloud,
            ha_data=ha_data,
        )

    return PlannerOutput(
        lane=cast(Lane, lane),
        ops=ops,
        unknown=_str_tuple(data.get("unknown")),
        ask=ask,
        clarify=clarify,
        qa=qa,
        reply=_opt_str(data.get("reply")),
        ok_reply=_opt_str(data.get("ok_reply")),
        fail_reply=_opt_str(data.get("fail_reply")),
    )
