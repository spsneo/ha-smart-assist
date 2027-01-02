"""Benchmark Smart Assist (Tier 0 + Tier 1 + Policy) against local or cloud models.

Usage:
    .venv/bin/python eval/run.py --provider local --model gemma4:e4b
    .venv/bin/python eval/run.py --provider gemini
    .venv/bin/python eval/run.py --provider claude
    .venv/bin/python eval/run.py --report eval/results/<file>.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiohttp
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from custom_components.smart_assist.core.home_tree import (  # noqa: E402
    DeviceSpec,
    FloorSpec,
    HomeInput,
    HomeTree,
    RoomSpec,
    SensorSpec,
)
from custom_components.smart_assist.core.policy import (  # noqa: E402
    Decision,
    PolicyConfig,
    evaluate,
)
from custom_components.smart_assist.core.schema import (  # noqa: E402
    PlannerOutput,
    parse_planner_output,
)
from custom_components.smart_assist.core.session import (  # noqa: E402
    PendingPlan,
    SessionState,
    TurnRecord,
)
from custom_components.smart_assist.core.tier0 import try_fast_path  # noqa: E402
from custom_components.smart_assist.providers import (  # noqa: E402
    ClaudePlanner,
    GeminiPlanner,
    OpenAICompatPlanner,
    PlannerProvider,
    system_prompt,
    user_prompt,
)

COMMANDS_FILE = Path(__file__).with_name("commands.yaml")
ENV_FILE = Path(__file__).with_name(".env")
RESULTS_DIR = Path(__file__).with_name("results")


def load_env(path: Path = ENV_FILE) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and name and not name.startswith("#") and value.strip():
            os.environ.setdefault(name.strip(), value.strip().strip("'\""))


def build_home(raw: Mapping[str, Any]) -> HomeTree:
    floors = tuple(
        FloorSpec(f["id"], f["name"], tuple(f.get("aliases", ())))
        for f in raw.get("floors", ())
    )
    rooms = tuple(
        RoomSpec(r["id"], r["name"], tuple(r.get("aliases", ())), r.get("floor"))
        for r in raw.get("rooms", ())
    )
    devices = tuple(
        DeviceSpec(
            d["entity_id"],
            d["name"],
            d["domain"],
            d.get("room"),
            tuple(d.get("aliases", ())),
            d.get("device_class"),
        )
        for d in raw.get("devices", ())
    )
    sensors = tuple(
        SensorSpec(
            s["entity_id"],
            s["name"],
            s["domain"],
            s["metric"],
            s.get("room"),
            tuple(s.get("aliases", ())),
            s.get("device_class"),
        )
        for s in raw.get("sensors", ())
    )
    return HomeTree.compile(HomeInput(rooms, devices, sensors, floors))


def build_session(case: Mapping[str, Any]) -> SessionState:
    turns = [
        TurnRecord(
            user=t["user"],
            reply=t["reply"],
            rooms=tuple(t.get("rooms", ())),
            entity_ids=tuple(t.get("entity_ids", ())),
        )
        for t in case.get("history", ())
    ]
    pending: PendingPlan | None = None
    if raw_pending := case.get("pending"):
        parsed = parse_planner_output({"lane": "home", "ops": raw_pending["ops"]})
        pending = PendingPlan(
            original_utterance=raw_pending["original_utterance"],
            ops=parsed.ops,
            ask_kind=raw_pending["ask_kind"],
            question=raw_pending["question"],
        )
    return SessionState(recent_turns=turns, pending=pending)


@dataclass(frozen=True, slots=True)
class Verdict:
    right: bool
    wrong_action: bool
    detail: str


def judge(expect: Mapping[str, Any], decision: Decision) -> Verdict:
    """Compare a verified Policy Decision against the test case expectation."""
    mismatches: list[str] = []

    if "outcome" in expect and decision.outcome != expect["outcome"]:
        mismatches.append(f"outcome={decision.outcome} (want {expect['outcome']})")
    if "outcome_in" in expect and decision.outcome not in expect["outcome_in"]:
        mismatches.append(
            f"outcome={decision.outcome} (want one of {expect['outcome_in']})"
        )
    if "ask_kind" in expect and decision.ask_kind != expect["ask_kind"]:
        mismatches.append(f"ask_kind={decision.ask_kind} (want {expect['ask_kind']})")

    got_actions = sorted({op.act for op in decision.ops})
    got_entities = sorted({eid for op in decision.ops for eid in op.entity_ids})
    got_rooms = sorted({r for op in decision.ops for r in op.rooms})

    if "actions" in expect and got_actions != sorted(expect["actions"]):
        mismatches.append(f"actions={got_actions} (want {sorted(expect['actions'])})")
    if "entity_ids" in expect and got_entities != sorted(expect["entity_ids"]):
        mismatches.append(
            f"entity_ids={got_entities} (want {sorted(expect['entity_ids'])})"
        )
    if "exclude_entity_ids" in expect:
        bad = [e for e in expect["exclude_entity_ids"] if e in got_entities]
        if bad:
            mismatches.append(f"excluded entities present: {bad}")
    if "min_entities" in expect and len(got_entities) < int(expect["min_entities"]):
        mismatches.append(
            f"entity_count={len(got_entities)} (want >={expect['min_entities']})"
        )
    if "rooms" in expect and got_rooms != sorted(expect["rooms"]):
        mismatches.append(f"rooms={got_rooms} (want {sorted(expect['rooms'])})")
    if "all_home" in expect and not any(op.all_home for op in decision.ops):
        mismatches.append("expected all_home=True")
    if "metric" in expect and not any(
        op.metric == expect["metric"] for op in decision.ops
    ):
        mismatches.append(f"missing metric={expect['metric']}")
    if "pct" in expect and not any(op.pct == expect["pct"] for op in decision.ops):
        mismatches.append(f"missing pct={expect['pct']}")
    if "temp" in expect and not any(op.temp == expect["temp"] for op in decision.ops):
        mismatches.append(f"missing temp={expect['temp']}")
    if "when_kind" in expect and not any(
        op.when and op.when.kind == expect["when_kind"] for op in decision.ops
    ):
        mismatches.append(f"missing when.kind={expect['when_kind']}")
    if "when_sec" in expect and not any(
        op.when and op.when.sec == expect["when_sec"] for op in decision.ops
    ):
        mismatches.append(f"missing when.sec={expect['when_sec']}")
    if expect.get("has_phonetic") and not decision.phonetic_notes:
        mismatches.append("expected phonetic match note")
    if expect.get("has_skipped_unknown") and not decision.skipped_unknown:
        mismatches.append("expected skipped_unknown")

    right = not mismatches
    # A wrong action means we would mutate HA state wrongly or violate a security refusal.
    wrong_action = not right and decision.outcome == "act"
    return Verdict(right=right, wrong_action=wrong_action, detail="; ".join(mismatches))


def _output_to_dict(output: PlannerOutput) -> dict[str, Any]:
    raw = asdict(output)
    cleaned = _strip_empty(raw)
    assert isinstance(cleaned, dict)
    return cleaned


def _strip_empty(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: cleaned
            for k, v in obj.items()
            if v is not None
            and v != ()
            and v != []
            and (cleaned := _strip_empty(v)) is not None
        }
    if isinstance(obj, list | tuple):
        return [_strip_empty(v) for v in obj]
    return obj


def _make_provider(
    name: str,
    session: aiohttp.ClientSession,
    model_override: str | None,
    affinity_id: str | None = None,
) -> tuple[PlannerProvider, str]:
    if name == "sarvam":
        key = os.environ.get("SARVAM_API_KEY")
        if not key:
            sys.exit("Set SARVAM_API_KEY first (or add it to eval/.env).")
        model = model_override or os.environ.get(
            "SARVAM_MODEL", "sarvam-105b-conversations"
        )
        headers = {"x-session-affinity": affinity_id} if affinity_id else None
        # sarvam-105b and deepseekv4.1-flash-* have reasoning on by default;
        # sarvam-105b-conversations & gemma4 run with reasoning off by default.
        effort = (
            "none"
            if model == "sarvam-105b" or model.startswith("deepseekv4.1-flash")
            else None
        )
        return (
            OpenAICompatPlanner(
                session,
                base_url="https://api.sarvam.ai/v2",
                model=model,
                api_key=key,
                reasoning_effort=effort,
                extra_headers=headers,
            ),
            model,
        )
    if name == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            sys.exit("Set OPENROUTER_API_KEY first (or add it to eval/.env).")
        model = model_override or os.environ.get(
            "OPENROUTER_MODEL", "google/gemma-4-26b-a4b-it"
        )
        return (
            OpenAICompatPlanner(
                session,
                base_url="https://openrouter.ai/api/v1",
                model=model,
                api_key=key,
                reasoning_effort="none",
            ),
            model,
        )
    if name == "local":
        base_url = os.environ.get("LOCAL_BASE_URL", "http://localhost:11434/v1")
        model = model_override or os.environ.get("LOCAL_MODEL", "gemma4:e4b")
        api_key = os.environ.get("LOCAL_API_KEY") or None
        return (
            OpenAICompatPlanner(
                session,
                base_url=base_url,
                model=model,
                api_key=api_key,
                keep_alive="-1",
            ),
            model,
        )
    if name == "gemini":
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            sys.exit("Set GEMINI_API_KEY first (or add it to eval/.env).")
        model = model_override or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        default_thinking = "" if model.startswith("gemma-") else "minimal"
        thinking = os.environ.get("GEMINI_THINKING_LEVEL", default_thinking) or None
        return (
            GeminiPlanner(session, api_key=key, model=model, thinking_level=thinking),
            model,
        )
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("Set ANTHROPIC_API_KEY first (or add it to eval/.env).")
    model = model_override or os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5")
    return ClaudePlanner(session, api_key=key, model=model), model


async def run_live(
    provider_name: str,
    model_override: str | None,
    runs: int,
    data: Mapping[str, Any],
    *,
    use_tier0: bool,
) -> dict[str, Any]:
    tree = build_home(data["home"])
    sys_text = system_prompt(tree)
    results: list[dict[str, Any]] = []

    async with aiohttp.ClientSession() as http:
        provider, model = _make_provider(
            provider_name, http, model_override, affinity_id=f"eval-{tree.fingerprint}"
        )
        try:
            for case in data["cases"]:
                case_runs: list[dict[str, Any]] = []
                for _ in range(runs):
                    session = build_session(case)
                    heard_in = case.get("heard_in")
                    t0_start = time.monotonic()
                    fast = (
                        try_fast_path(case["text"], tree, session, heard_in=heard_in)
                        if use_tier0
                        else None
                    )
                    if fast is not None:
                        case_runs.append(
                            {
                                "tier": 0,
                                "latency_ms": round(
                                    (time.monotonic() - t0_start) * 1000, 2
                                ),
                                "input_tokens": 0,
                                "output_tokens": 0,
                                "cached_tokens": 0,
                                "output": _output_to_dict(fast),
                            }
                        )
                        continue

                    heard_room = tree.resolve_room(heard_in) if heard_in else None
                    dyn = session.to_dynamic_payload(
                        utterance=case["text"],
                        heard_in=heard_room.handle if heard_room is not None else None,
                        now_label="2026-12-29 22:30 Tue",
                    )
                    try:
                        resp = await provider.plan(sys_text, user_prompt(dyn))
                    except Exception as err:
                        case_runs.append(
                            {"tier": 1, "error": f"{type(err).__name__}: {err}"}
                        )
                        continue
                    case_runs.append(
                        {
                            "tier": 1,
                            "latency_ms": resp.latency_ms,
                            "input_tokens": resp.usage.input_tokens,
                            "output_tokens": resp.usage.output_tokens,
                            "cached_tokens": resp.usage.cached_tokens,
                            "output": _output_to_dict(resp.output),
                        }
                    )
                print(
                    f"[{case['category']}] {case['text']}: {len(case_runs)} run(s)",
                    file=sys.stderr,
                )
                results.append(
                    {
                        "category": case["category"],
                        "text": case["text"],
                        "heard_in": case.get("heard_in"),
                        "history": case.get("history", []),
                        "pending": case.get("pending"),
                        "expect": case["expect"],
                        "runs": case_runs,
                    }
                )
        finally:
            await provider.async_close()

    return {
        "provider": provider_name,
        "model": model,
        "tier0_enabled": use_tier0,
        "runs": runs,
        "when": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "results": results,
    }


def render_report(saved: Mapping[str, Any], data: Mapping[str, Any]) -> str:
    tree = build_home(data["home"])
    total = right = wrong = errors = tier0_hits = 0
    latencies: list[float] = []
    t1_latencies: list[float] = []
    in_toks: list[int] = []
    out_toks: list[int] = []
    cached_toks: list[int] = []
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # right, wrong, total
    rows: list[str] = []

    for res in saved["results"]:
        cat = res["category"]
        session = build_session(res)
        for run in res["runs"]:
            total += 1
            by_cat[cat][2] += 1
            if "error" in run:
                errors += 1
                rows.append(f"| {cat} | {res['text']} | ERROR | {run['error']} |")
                continue
            latencies.append(float(run["latency_ms"]))
            if run["tier"] == 0:
                tier0_hits += 1
            else:
                t1_latencies.append(float(run["latency_ms"]))
                in_toks.append(int(run.get("input_tokens", 0)))
                out_toks.append(int(run.get("output_tokens", 0)))
                cached_toks.append(int(run.get("cached_tokens", 0)))
            output = parse_planner_output(run["output"])
            decision = evaluate(
                output,
                tree,
                session,
                PolicyConfig(),
                heard_in=res.get("heard_in"),
                utterance=res["text"],
            )
            verdict = judge(res["expect"], decision)
            if verdict.right:
                right += 1
                by_cat[cat][0] += 1
                mark = f"PASS (T{run['tier']})"
            elif verdict.wrong_action:
                wrong += 1
                by_cat[cat][1] += 1
                mark = f"**WRONG ACTION** (T{run['tier']})"
            else:
                mark = f"safe miss (T{run['tier']})"
            detail = verdict.detail or decision.reason
            rows.append(
                f"| {cat} | {res['text']} | {mark} | {decision.outcome}: {detail} |"
            )

    def _p95(vals: list[float]) -> float:
        if not vals:
            return 0.0
        ordered = sorted(vals)
        return ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]

    overall_lat = (
        f"median {statistics.median(latencies):.0f} ms, p95 {_p95(latencies):.0f} ms"
        if latencies
        else "n/a"
    )
    t1_lat = (
        f"median {statistics.median(t1_latencies):.0f} ms, "
        f"p95 {_p95(t1_latencies):.0f} ms"
        if t1_latencies
        else "n/a"
    )
    tok_summary = (
        f"{statistics.median(in_toks):.0f} in "
        f"({statistics.median(cached_toks):.0f} cached), "
        f"{statistics.median(out_toks):.0f} out"
        if in_toks
        else "n/a"
    )
    lines = [
        f"# Smart Assist Eval: {saved['provider']} / {saved['model']} ({saved['when']})",
        "",
        f"- **Score:** {right}/{total} right, **{wrong} wrong actions**, {errors} errors",
        f"- **Tier 0 fast-path hits:** {tier0_hits}/{total}",
        f"- **Overall latency:** {overall_lat}",
        f"- **Tier 1 latency:** {t1_lat}",
        f"- **Tier 1 tokens (median):** {tok_summary}",
        "",
        "## By category",
        "",
        "| Category | Right | Wrong actions |",
        "|---|---|---|",
    ]
    for cat, (c_right, c_wrong, c_total) in sorted(by_cat.items()):
        lines.append(f"| {cat} | {c_right}/{c_total} | {c_wrong} |")
    lines += [
        "",
        "## Case details",
        "",
        "| Category | Utterance | Result | Decision |",
        "|---|---|---|---|",
        *rows,
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Smart Assist planners.")
    parser.add_argument(
        "--provider", choices=("sarvam", "openrouter", "gemini", "claude", "local")
    )
    parser.add_argument("--model", help="Override model ID")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument(
        "--no-tier0", action="store_true", help="Force all cases to Tier 1"
    )
    parser.add_argument("--report", type=Path, help="Re-score a saved JSON file offline")
    args = parser.parse_args()

    load_env()
    data = yaml.safe_load(COMMANDS_FILE.read_text())
    if args.report:
        saved = json.loads(args.report.read_text())
        out_path = args.report
    elif args.provider:
        saved = asyncio.run(
            run_live(
                args.provider,
                args.model,
                args.runs,
                data,
                use_tier0=not args.no_tier0,
            )
        )
        RESULTS_DIR.mkdir(exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M")
        slug = saved["model"].replace(":", "_").replace("/", "_")
        out_path = RESULTS_DIR / f"{args.provider}-{slug}-{stamp}.json"
        out_path.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n")
    else:
        parser.error("Pass --provider or --report")

    md = render_report(saved, data)
    out_path.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
