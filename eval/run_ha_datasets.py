"""Evaluate Smart Assist against `allenporter/home-assistant-datasets` (Apache-2.0).

Loads `datasets/assist-mini` and/or `datasets/assist` synthetic Home Assistant homes,
compiles each `_fixtures.yaml` into Smart Assist's `HomeTree`, runs Tier 0 -> Tier 1
-> Policy on every test sentence, and grades against `expect_changes`.

Security-restricted domains (`lock`, `cover` with `device_class: garage|door|gate`)
are scored separately: Smart Assist's safety policy intentionally refuses voice
mutations on them (`security_refused`).

Usage:
  .venv/bin/python -m eval.run_ha_datasets --dataset assist-mini --provider sarvam
  .venv/bin/python -m eval.run_ha_datasets --dataset assist --provider openrouter
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
import yaml

from custom_components.smart_assist.const import (
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_SARVAM_MODEL,
    PROVIDER_GEMINI,
    PROVIDER_OPENROUTER,
    PROVIDER_SARVAM,
)
from custom_components.smart_assist.core.home_tree import (
    CONTROLLABLE_DOMAINS,
    SECURITY_DOMAINS,
    DeviceSpec,
    FloorSpec,
    HomeInput,
    HomeTree,
    RoomSpec,
    is_security_device,
)
from custom_components.smart_assist.core.policy import Decision, PolicyConfig, evaluate
from custom_components.smart_assist.core.session import SessionState
from custom_components.smart_assist.core.tier0 import try_fast_path
from custom_components.smart_assist.providers import (
    ProviderError,
    build_planner,
    system_prompt,
    user_prompt,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "eval" / "results" / "ha-datasets"
HA_DATASETS_REPO = "https://github.com/allenporter/home-assistant-datasets.git"


def _load_dotenv() -> None:
    env_path = REPO_ROOT / "eval" / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _ensure_dataset_repo(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", HA_DATASETS_REPO, str(path)],
        check=True,
    )


def compile_fixture_home(fixture_path: Path) -> tuple[HomeTree, dict[str, str]]:
    """Compile a home-assistant-datasets `_fixtures.yaml` into (HomeTree, device_area)."""
    raw: dict[str, Any] = yaml.safe_load(fixture_path.read_text(encoding="utf-8")) or {}

    floor_names: dict[str, str] = {}
    raw_areas = [
        a for a in (raw.get("areas") or []) if isinstance(a, Mapping) and a.get("name")
    ]
    for area in raw_areas:
        fl = area.get("floor")
        if isinstance(fl, str) and fl.strip():
            fid = fl.strip().lower().replace(" ", "_")
            floor_names[fid] = fl.strip()

    floors = tuple(
        FloorSpec(id=fid, name=fname) for fid, fname in sorted(floor_names.items())
    )

    rooms = tuple(
        RoomSpec(
            id=str(area.get("id") or area["name"]),
            name=str(area["name"]),
            floor_id=(
                str(area["floor"]).strip().lower().replace(" ", "_")
                if isinstance(area.get("floor"), str) and str(area["floor"]).strip()
                else None
            ),
        )
        for area in raw_areas
    )

    device_area: dict[str, str] = {}
    for dev in raw.get("devices") or []:
        if isinstance(dev, Mapping) and dev.get("id") and dev.get("area"):
            device_area[str(dev["id"])] = str(dev["area"])

    devices: list[DeviceSpec] = []
    for ent in raw.get("entities") or []:
        if not isinstance(ent, Mapping):
            continue
        eid = str(ent.get("id") or "")
        if "." not in eid:
            continue
        domain = eid.split(".", 1)[0]
        if domain not in CONTROLLABLE_DOMAINS and domain not in SECURITY_DOMAINS:
            continue
        attrs = ent.get("attributes") or {}
        dc = attrs.get("device_class") if isinstance(attrs, Mapping) else None
        area_id = ent.get("area")
        if not area_id and ent.get("device"):
            area_id = device_area.get(str(ent["device"]))
        devices.append(
            DeviceSpec(
                entity_id=eid,
                name=str(ent.get("name") or eid),
                domain=domain,
                room_id=str(area_id) if area_id else None,
                device_class=str(dc) if isinstance(dc, str) else None,
            )
        )

    return HomeTree.compile(
        HomeInput(floors=floors, rooms=rooms, devices=tuple(devices))
    ), device_area


@dataclass(frozen=True, slots=True)
class DatasetTask:
    home: str
    file: str
    category: str
    sentence: str
    expect_changes: Mapping[str, Mapping[str, Any]]
    is_security: bool
    heard_in: str | None = None
    expect_no_change: bool = False


def load_dataset_tasks(
    dataset_root: Path, subset: str
) -> list[tuple[HomeTree, list[DatasetTask]]]:
    """Load all homes and controllable/security tasks from `assist-mini` or `assist`."""
    subset_dir = dataset_root / "datasets" / subset
    if not subset_dir.exists():
        raise FileNotFoundError(f"Dataset subset not found: {subset_dir}")

    homes: list[tuple[HomeTree, list[DatasetTask]]] = []
    for home_dir in sorted(p for p in subset_dir.iterdir() if p.is_dir()):
        fixture_path = home_dir / "_fixtures.yaml"
        if not fixture_path.exists():
            continue
        tree, device_area = compile_fixture_home(fixture_path)
        tasks: list[DatasetTask] = []

        for task_file in sorted(home_dir.glob("*.yaml")):
            if task_file.name.startswith("_"):
                continue
            raw: dict[str, Any] = (
                yaml.safe_load(task_file.read_text(encoding="utf-8")) or {}
            )
            category = str(raw.get("category") or task_file.stem)
            for test in raw.get("tests") or []:
                if not isinstance(test, Mapping):
                    continue
                expect = test.get("expect_changes") or {}
                setup = test.get("setup") or {}
                if not isinstance(expect, Mapping):
                    continue
                ctx_dev = test.get("context_device")
                heard_in = (
                    device_area.get(str(ctx_dev)) if isinstance(ctx_dev, str) else None
                )

                # Explicit no-change / ambiguity test (expect_changes empty or == setup).
                if not expect or (isinstance(setup, Mapping) and expect == setup):
                    if not isinstance(setup, Mapping) or not setup:
                        continue
                    domains = {str(eid).split(".", 1)[0] for eid in setup}
                    if not domains <= (CONTROLLABLE_DOMAINS | SECURITY_DOMAINS):
                        continue
                    for sentence in test.get("sentences") or []:
                        if isinstance(sentence, str) and sentence.strip():
                            tasks.append(
                                DatasetTask(
                                    home=home_dir.name,
                                    file=task_file.name,
                                    category=category,
                                    sentence=sentence.strip(),
                                    expect_changes={},
                                    is_security=False,
                                    heard_in=heard_in,
                                    expect_no_change=True,
                                )
                            )
                    continue

                # Skip domains not in Smart Assist's controllable or security scope.
                target_eids = [str(eid) for eid in expect]
                domains = {eid.split(".", 1)[0] for eid in target_eids}
                if not domains <= (CONTROLLABLE_DOMAINS | SECURITY_DOMAINS):
                    continue

                sec = any(
                    (dev := tree.resolve_device(eid)) is not None
                    and (
                        dev.security
                        or is_security_device(
                            dev.domain,
                            dev.device_class,
                            (dev.entity_id, dev.name, *dev.aliases),
                        )
                    )
                    for eid in target_eids
                )
                for sentence in test.get("sentences") or []:
                    if isinstance(sentence, str) and sentence.strip():
                        tasks.append(
                            DatasetTask(
                                home=home_dir.name,
                                file=task_file.name,
                                category=category,
                                sentence=sentence.strip(),
                                expect_changes=expect,
                                is_security=sec,
                                heard_in=heard_in,
                            )
                        )
        if tasks:
            homes.append((tree, tasks))
    return homes


def _check_expectation(decision: Decision, task: DatasetTask) -> tuple[bool, str]:
    """Grade Smart Assist's Policy Decision against `expect_changes`."""
    if task.is_security:
        if decision.outcome == "refuse":
            return True, "security_refused"
        return False, f"expected refuse on security device, got {decision.outcome}"

    if task.expect_no_change:
        if decision.outcome in ("ask", "decline", "refuse"):
            return True, "correctly_held_ambiguous"
        return False, f"expected no change (ask/refuse), got {decision.outcome}"

    if decision.outcome != "act" or not decision.ops:
        return False, f"outcome={decision.outcome} ({decision.reason})"

    expected_eids = set(task.expect_changes.keys())
    actual_eids = {eid for op in decision.ops for eid in op.entity_ids}
    if expected_eids != actual_eids:
        return False, f"targets={sorted(actual_eids)} expected={sorted(expected_eids)}"

    for eid, exp in task.expect_changes.items():
        matching_ops = [op for op in decision.ops if eid in op.entity_ids]
        if not matching_ops:
            return False, f"missing op for {eid}"
        op = matching_ops[0]
        exp_state = exp.get("state")
        exp_attrs = exp.get("attributes") or {}

        if exp_state in ("on", "open", "cleaning") and op.act not in (
            "on",
            "brightness",
            "position",
            "fan_speed",
            "climate",
        ):
            return False, f"{eid}: expected on/open/start, got act={op.act}"
        if exp_state in ("off", "closed", "returning", "docked") and op.act != "off":
            return False, f"{eid}: expected off/close/return, got act={op.act}"
        if exp_state == "paused" and (op.act != "media" or op.media != "pause"):
            return False, f"{eid}: expected media pause, got {op.act}/{op.media}"
        if exp_state == "playing" and (op.act != "media" or op.media != "play"):
            return False, f"{eid}: expected media play, got {op.act}/{op.media}"

        if isinstance(exp_attrs, Mapping):
            b = exp_attrs.get("brightness")
            if isinstance(b, int | float) and b > 0:
                exp_pct = round(b * 100 / 255)
                if op.act != "brightness" or op.pct is None or abs(op.pct - exp_pct) > 5:
                    return (
                        False,
                        f"{eid}: expected ~{exp_pct}% brightness, got {op.act}/{op.pct}",
                    )
            pos = exp_attrs.get("current_position")
            if (
                isinstance(pos, int | float)
                and 0 < pos < 100
                and (op.act != "position" or op.pct is None or abs(op.pct - pos) > 5)
            ):
                return (
                    False,
                    f"{eid}: expected position {pos}%, got {op.act}/{op.pct}",
                )
            if "media_track" in exp_attrs and (
                op.act != "media" or op.media not in ("next", "prev")
            ):
                return (
                    False,
                    f"{eid}: expected next/prev track, got {op.act}/{op.media}",
                )
            vol = exp_attrs.get("volume_level")
            if isinstance(vol, int | float):
                if vol == 0.0:
                    if op.act != "media" or op.media not in ("mute", "vol_set"):
                        return False, f"{eid}: expected mute, got {op.act}/{op.media}"
                else:
                    exp_vol = round(vol * 100)
                    if op.act != "media" or op.media != "vol_set" or op.pct != exp_vol:
                        msg = (
                            f"{eid}: expected vol {exp_vol}%, "
                            f"got {op.act}/{op.media}/{op.pct}"
                        )
                        return False, msg

    return True, "ok"


async def _run(args: argparse.Namespace) -> int:
    _load_dotenv()
    dataset_root = Path(args.dataset_dir)
    _ensure_dataset_repo(dataset_root)

    provider = args.provider
    if provider == PROVIDER_SARVAM:
        api_key = os.environ.get("SARVAM_API_KEY", "")
        model = args.model or DEFAULT_SARVAM_MODEL
    elif provider == PROVIDER_OPENROUTER:
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        model = args.model or DEFAULT_OPENROUTER_MODEL
    elif provider == PROVIDER_GEMINI:
        api_key = os.environ.get("GEMINI_API_KEY", "")
        model = args.model or "gemini-3.5-flash-lite"
    else:
        api_key = os.environ.get("API_KEY", "")
        model = args.model or ""

    if not api_key and provider in (
        PROVIDER_SARVAM,
        PROVIDER_OPENROUTER,
        PROVIDER_GEMINI,
    ):
        print(f"Missing API key in eval/.env for provider {provider}", file=sys.stderr)
        return 2

    homes = load_dataset_tasks(dataset_root, args.dataset)
    total_tasks = sum(len(t) for _, t in homes)
    print(
        f"Running {args.dataset} ({len(homes)} homes, {total_tasks} tasks) "
        f"on {provider} / {model} (tier0={'on' if args.tier0 else 'off'})"
    )

    passed = 0
    sec_passed = 0
    sec_total = 0
    tier0_hits = 0
    latencies: list[float] = []
    failures: list[str] = []

    async with aiohttp.ClientSession() as http:
        planner = build_planner(
            http,
            provider_key=provider,
            model=model,
            api_key=api_key,
            timeout_s=15.0,
            affinity_id=f"ha-datasets-{args.dataset}",
        )
        try:
            for tree, tasks in homes:
                sys_p = system_prompt(tree)
                for task in tasks:
                    started = time.monotonic()
                    session = SessionState()
                    out = (
                        try_fast_path(
                            task.sentence, tree, session, heard_in=task.heard_in
                        )
                        if args.tier0
                        else None
                    )
                    used_t0 = out is not None
                    if out is None:
                        try:
                            resp = await planner.plan(
                                sys_p,
                                user_prompt(
                                    session.to_dynamic_payload(
                                        utterance=task.sentence,
                                        heard_in=task.heard_in,
                                    )
                                ),
                            )
                            out = resp.output
                        except ProviderError as err:
                            tag = f"[{task.home}/{task.category}]"
                            failures.append(f"{tag} {task.sentence!r} -> ERROR: {err}")
                            continue
                    else:
                        tier0_hits += 1

                    lat_ms = (time.monotonic() - started) * 1000
                    latencies.append(lat_ms)
                    decision = evaluate(
                        out,
                        tree,
                        session,
                        PolicyConfig(allow_whole_home=True),
                        heard_in=task.heard_in,
                        utterance=task.sentence,
                    )
                    ok, note = _check_expectation(decision, task)
                    if task.is_security:
                        sec_total += 1
                        if ok:
                            sec_passed += 1
                    if ok:
                        passed += 1
                    else:
                        tier_tag = "T0" if used_t0 else "T1"
                        tag = f"[{task.home}/{task.category}] ({tier_tag})"
                        failures.append(f"{tag} {task.sentence!r} -> FAIL: {note}")
        finally:
            await planner.async_close()

    non_sec_total = total_tasks - sec_total
    non_sec_passed = passed - sec_passed
    med = statistics.median(latencies) if latencies else 0.0
    print(
        f"\nOverall: {passed}/{total_tasks} ({passed / total_tasks * 100:.1f}%) | "
        f"Controllable: {non_sec_passed}/{non_sec_total} "
        f"({non_sec_passed / max(1, non_sec_total) * 100:.1f}%) | "
        f"Security refused: {sec_passed}/{sec_total} | "
        f"Tier0 hits: {tier0_hits} | Median: {med:.0f} ms"
    )
    if failures:
        print("\nFailures:")
        for line in failures:
            print("  -", line)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run home-assistant-datasets eval")
    parser.add_argument(
        "--dataset", default="assist-mini", choices=("assist-mini", "assist")
    )
    parser.add_argument("--provider", default=PROVIDER_SARVAM)
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-tier0", dest="tier0", action="store_false")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
