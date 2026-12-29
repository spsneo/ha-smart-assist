"""Tests for PlannerOutput schema parsing and validation."""

from __future__ import annotations

import pytest

from custom_components.smart_assist.core.schema import (
    PLANNER_JSON_SCHEMA,
    SchemaError,
    parse_planner_output,
)


def test_parse_compact_home_plan() -> None:
    raw = (
        '{"lane":"home","ops":['
        '{"act":"off","rooms":["r1","r2"],"kinds":["light"],"match":"exact"},'
        '{"act":"off","rooms":["r3"],"kinds":["light"],"match":"phonetic"}'
        "]}"
    )
    out = parse_planner_output(raw)
    assert out.lane == "home"
    assert len(out.ops) == 2
    assert out.ops[1].match == "phonetic"


def test_parse_strips_markdown_fences() -> None:
    raw = '```json\n{"lane":"decline","reply":"Skipping that one."}\n```'
    out = parse_planner_output(raw)
    assert out.lane == "decline"
    assert out.reply == "Skipping that one."


def test_parse_schedule_qa_and_clarify() -> None:
    sched = parse_planner_output(
        {
            "lane": "home",
            "ops": [
                {
                    "act": "on",
                    "ids": ["d1"],
                    "when": {"kind": "duration", "sec": 1800},
                }
            ],
        }
    )
    assert sched.ops[0].when is not None
    assert sched.ops[0].when.sec == 1800

    qa = parse_planner_output(
        {"lane": "qa", "qa": {"answer": "432.", "needs_web": False}}
    )
    assert qa.qa is not None and qa.qa.answer == "432."

    clarify = parse_planner_output(
        {"lane": "clarify", "clarify": {"res": "pick", "picked": "d2"}}
    )
    assert clarify.clarify is not None and clarify.clarify.picked == "d2"


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[]",
        {"lane": "bogus"},
        {"lane": "home", "ops": "not-a-list"},
        {"lane": "home", "ops": [{"act": "fly"}]},
        {"lane": "home", "ops": [{"act": "on", "when": {"kind": "invalid"}}]},
        {"lane": "home", "ask": {"kind": "confirm", "question": ""}},
        {"lane": "clarify", "clarify": {"res": "unknown"}},
        {"lane": "qa", "qa": {"needs_web": "yes"}},
    ],
)
def test_invalid_payloads_raise_schema_error(bad: object) -> None:
    with pytest.raises(SchemaError):
        parse_planner_output(bad)  # type: ignore[arg-type]


def test_json_schema_is_flat_for_gguf_compatibility() -> None:
    assert "$ref" not in str(PLANNER_JSON_SCHEMA)
    assert "oneOf" not in str(PLANNER_JSON_SCHEMA)


def test_all_null_when_stub_normalized_to_none() -> None:
    parsed = parse_planner_output(
        {
            "lane": "home",
            "ops": [
                {
                    "act": "media",
                    "media": "vol_set",
                    "pct": 50,
                    "when": {"kind": "delay", "sec": None, "at": None},
                }
            ],
        }
    )
    assert parsed.ops[0].when is None
    assert parsed.ops[0].media == "vol_set"
    assert parsed.ops[0].pct == 50
