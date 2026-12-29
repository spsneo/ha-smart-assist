"""Tests for the offline evaluation harness and commands.yaml integrity."""

from __future__ import annotations

from pathlib import Path

import yaml

from eval.run import COMMANDS_FILE, build_home, build_session, judge, render_report


def test_commands_yaml_loads_and_compiles() -> None:
    data = yaml.safe_load(Path(COMMANDS_FILE).read_text())
    tree = build_home(data["home"])
    assert len(tree.rooms) == 11
    assert len(tree.devices) == 25
    assert len(tree.sensors) == 7
    assert len(data["cases"]) >= 60

    for case in data["cases"]:
        session = build_session(case)
        assert isinstance(case["text"], str) and case["text"]
        assert "expect" in case
        assert session is not None


def test_offline_report_renders_cleanly() -> None:
    data = yaml.safe_load(Path(COMMANDS_FILE).read_text())
    sample = {
        "provider": "local",
        "model": "gemma4:e4b",
        "runs": 1,
        "when": "2026-12-29 22:30 UTC",
        "results": [
            {
                "category": "basic_control",
                "text": "Turn off the study light",
                "expect": {
                    "outcome": "act",
                    "actions": ["off"],
                    "entity_ids": ["light.study_room"],
                },
                "runs": [
                    {
                        "tier": 0,
                        "latency_ms": 0.4,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cached_tokens": 0,
                        "output": {
                            "lane": "home",
                            "ops": [{"act": "off", "ids": ["light.study_room"]}],
                        },
                    }
                ],
            }
        ],
    }
    md = render_report(sample, data)
    assert "1/1 right, **0 wrong actions**" in md
    assert judge({"outcome": "act"}, _dummy_decision("ask")).wrong_action is False


def _dummy_decision(outcome: str):  # type: ignore[no-untyped-def]
    from custom_components.smart_assist.core.policy import Decision

    return Decision(outcome=outcome, reason="test")  # type: ignore[arg-type]
