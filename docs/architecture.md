# Smart Assist (`smart_assist`) — Architecture

Smart Assist is a 3-tier AI voice assistant for Home Assistant (`2026.11+`, Python `3.14`) built around one design principle:

> **AI models understand and propose; deterministic Python verifies, executes, schedules, and reports.**

Zero external SDK dependencies are bundled (`requirements: []` in `manifest.json`) — all HTTP calls use Home Assistant's shared `aiohttp.ClientSession` with strict per-request timeouts.

---

## 1. End-to-End Request Flow

```mermaid
flowchart TD
    A["Assist STT Utterance + satellite_id / device_id"] --> B["ha_bridge.compile_home_tree(hass)<br/>Assist-exposed entities only"]
    B --> C{"Tier 0 Fast-Path<br/>(< 5 ms, $0)"}
    C -- "Pending reply / Personal Phrase Cache / exact match" --> E["Policy & Verification Gate<br/>(core/policy.py)"]
    C -- "Miss (complex, Hinglish, Q&A, ambiguity)" --> D["Tier 1 Structured Planner<br/>(OpenRouter / Gemini / Sarvam / Claude / Local)"]
    D --> E
    E -- "refuse / decline / cancel" --> R0["Immediate Crisp Reply"]
    E -- "ask (ambiguous / phonetic / whole-home guard)" --> P["Hold PendingPlan in SessionStore<br/>continue_conversation = true"]
    E -- "qa / cloud_qa" --> Q["0 ms Local HA Time/Weather<br/>or Optional Tier 2 Q&A (Web Search)"]
    E -- "act / answer" --> X["Parallel Executor + VoiceScheduler<br/>(bounded 10 s per-call timeouts)"]
    X --> R["Precision Responder<br/>(0 ms deterministic or Tier 2 sensor summary)"]
    R --> L["Learn self-contained verified phrases<br/>into persisted Personal Phrase Cache"]
```

---

## 2. Core Components

### 2.1 Assist Exposure Boundary & Short-Handle Home Graph (`ha_bridge.py`, `core/home_tree.py`)
- Compiles **only** entities where `async_should_expose(hass, "conversation", entity_id)` is `True`, skipping disabled and diagnostic/config (`entity_category is not None`) entities.
- Strips leading/duplicate whitespace from Home Assistant entity, room, and floor names before prompting or TTS.
- Maps domains to human-meaningful kinds:
  - `fan` and `climate` entities matching `purifier` / `air clean` → `air_purifier` (prevents air purifiers like `dyson_local` from polluting AC queries).
  - `input_boolean` → `switch`.
  - Security flagging (`sec: true`): `lock`, `alarm_control_panel`, and `cover` with entrance `device_class` (`door`, `garage`, `gate`) or security cover names (`garage`, `gate`, `front door`, `main door`, `entry door`).
  - Read-only sensors classified into `air_quality`, `temperature`, `humidity`, `energy`, `openings`, `presence`, and `weather`.
- Emits deterministic short handles (`f1..`, `r1..`, `d1..`, `s1..`) with **zero live states and zero timestamps** so cloud prefix caches and local KV caches hit >95% of input tokens on every turn.

### 2.2 Tier 0 — Conservative Fast-Path & Personal Phrase Cache (`core/tier0.py`, `core/session.py`)
- **Pending micro-replies:** Instant `<2 ms` handling of `"yes"`, `"ok"`, `"cancel"`, `"never mind"` when a `PendingPlan` is active.
- **Personal Phrase Cache (persisted in `.storage`):**
  - Stores normalized phrases (stripping safe polite edges like `"please"` / `"thanks"`) mapped to **canonical real Home Assistant IDs** (`entity_id`, `room_id`, `floor_id`) — never ephemeral short handles (`d1`, `r1`) that shift when unrelated devices are added.
  - On lookup, validates every referenced ID against the live `HomeTree` and auto-evicts **only** stale entries whose entity/room was removed or unexposed.
  - Strictly exact normalized matching (no embeddings, eliminating dangerous high-cosine false positives like `"turn on"` vs `"turn off"`).
  - Never caches memory-dependent (`match="memory"`), phonetic (`match="phonetic"`), scheduled (`when != None`), or timer-ID ops.
- **Exact single-target English matcher:** Handles unambiguous `"turn on/off/open/close/toggle <device|room+kind>"` and `"is/are <target> on/off/open/closed/locked/unlocked"`.
- **Golden rule:** Tier 0 never guesses and **always** passes its output through the Policy Gate.

### 2.3 Tier 1 — Pluggable Structured Planner (`providers/`)
Configured from Home Assistant's ConfigFlow, Reconfigure, Reauth, and OptionsFlow via `PROVIDER_REGISTRY` ([providers/registry.py](file:///Users/spsneo/repos/personal/ha-smart-assist/custom_components/smart_assist/providers/registry.py)):

| Provider | Protocol | Default Model | Notes |
|---|---|---|---|
| **OpenRouter** *(Default)* | OpenAI-compatible `/chat/completions` | `deepseek/deepseek-v4.1-flash-1214` | Global single-key access (DeepSeek, Gemma 4, etc.) |
| **Google Gemini** | Interactions API (`v1beta/interactions`, `Api-Revision: 2026-05-20`, `store: false`) | `gemini-3.5-flash-lite` | `thinking_level: "minimal"`, strict `response_format` |
| **Sarvam Token Factory** | OpenAI-compatible `/v2/chat/completions` | `deepseekv4.1-flash-1214` | India-hosted (~350–450 ms, >96% prefix cache, `x-session-affinity`) |
| **Anthropic Claude** | Messages API (`/v1/messages`) | `claude-haiku-4-5` | Ephemeral prompt caching + forced `emit_plan` tool |
| **Custom OpenAI-compatible** | OpenAI-compatible `/chat/completions` | `gemma4:e4b` | Local Ollama, `llama-server`, vLLM, LM Studio, Groq |

The planner outputs a single flat `PLANNER_JSON_SCHEMA` object (`core/schema.py`) discriminated by `lane`: `home | clarify | qa | decline | refuse`.

### 2.4 Deterministic Policy & Verification Gate (`core/policy.py`)
Every `PlannerOutput` (Tier 0 and Tier 1 alike) is verified before anything touches Home Assistant:
- **Exposure & handle verification:** Expands handles back to real HA IDs; rejects unexposed or hallucinated IDs.
- **Security hard-block:** Mutations on `sec: true` entities always return `refuse`; read-only `state` queries on locks/doors are allowed.
- **Sole-device-of-kind resolution:** When an unscoped command specifies/implies a kind (e.g. *"Pause the music"*, *"Start cleaning"*) and the home has **exactly one** exposed device of that kind, resolves directly; with 2+ devices, asks to clarify.
- **Lenient vs. Strict risk rules:**
  - *Lenient* (`off` on lights, read-only `state`/`sensors`/`list_timers`): phonetic matches proceed; partial unknown mentions run valid targets and report skipped unknowns.
  - *Strict* (`on`, `toggle`, `brightness`, `position`, `fan_speed`, `climate`, `media`, non-light `off`, any scheduled op): phonetic matches, unknown mentions, or whole-home targets (unless `allow_whole_home` is enabled) **hold a `PendingPlan`** in `SessionStore` and ask a clarifying question (`continue_conversation = True`).
- **Safety nets:** Temporal regex prevents immediate firing if a timer/schedule utterance omitted `when`; media regex prevents `mute`/`pause` from mapping to `off`; schedule bounds strictly enforce `1..86400` seconds.

### 2.5 Parallel Executor, Persistent Scheduler & Precision Responder
- **Executor (`executor.py`):**
  - Pre-flight state checks skip `unavailable`/`unknown` entities (`unreachable`) and devices already in target state (`already`).
  - Runs all HA service calls concurrently via `asyncio.gather(..., return_exceptions=True)` with `asyncio.wait_for(..., timeout=10.0)` per call so one hung device never stalls Assist.
  - Supports `on`, `off`, `toggle`, `brightness`, `position`, `fan_speed`, `climate` (temp/mode), `media` (`play`/`pause`/`stop`/`next`/`prev`/`vol_up`/`vol_down`/`vol_set`/`mute`), `state`, `sensors`, `list_timers`, and `cancel_timer`.
- **Voice Scheduler (`scheduler.py` + `sensor.py`):**
  - Persists `delay`, `at` (next local wall-clock occurrence), `duration` (runs primary op now, schedules inverse only for reachable targets), and one-shot `on_state` (24 h TTL) in HA `.storage` — never modifying `automations.yaml`.
  - Restart recovery fires timed tasks `<= 5 min` overdue and prunes stale tasks `> 5 min` overdue; clean unload cancels all listeners and in-flight callbacks.
  - Exposes live count and task list via `sensor.smart_assist_*_scheduled_voice_tasks` and `smart_assist.cancel_schedule`.
- **Precision Responder (`responder.py`) & Grounded Synthesis (`providers/qa.py`):**
  - **Single-call natural replies (`ok_reply` / `fail_reply`):** Tier 1 optionally returns crisp, language-matched `ok_reply` and `fail_reply` strings in the same JSON planning call (zero extra round-trip; cached in `PhraseCache` for `<20 ms` Tier 0 replay). Strictly gated on factual outcomes: used for clean all-ok / all-failed control & schedule receipts, single-device yes/no `state` checks, and all-off `"any"` state checks.
  - **Grounded 2nd-pass synthesis:** Subjective multi-sensor summaries (`act="sensors"`, `shape="summary"`) and multi-device/open-ended Tier 1 `state` queries use Tier 2 (or automatically fall back to a lightweight `local_summarizer` on the configured Tier 1 provider when `tier2_mode` is `disabled`), strictly grounded in live HA readings and matching the user's language (English/Hinglish) — keeping Tier 0 hits at `<30 ms` / `$0`.
  - **Deterministic `0 ms` fallback:** Always used for mixed control receipts (some `ok`, some `already`/`unavailable`, or `skipped_unknown`), Tier 0 state hits without cached replies, timer lists, local HA time/weather (`ha_data`), and any 2nd-pass timeout/error.
  - **Optional Tier 2 (`disabled` | `same_as_tier1` | `separate`):** Required only for external cloud/web Q&A (supports Gemini Google Search grounding with automatic Free-Tier fallback).

### 2.6 Budget, Diagnostics & UI Lifecycle
- **Daily Token Budget (`budget.py`):** Persisted per-day token counter with midnight rollover and context-managed in-flight reservation so exceptions never leak quota (`0` = unlimited).
- **Diagnostics (`diagnostics.py` & `sensor.py`):** One-click **Download diagnostics** in HA with `async_redact_data` on API keys, reporting Home Graph stats, token usage, PhraseCache entries, active schedules, and the last 20 rich turn traces, plus a diagnostic `Last response latency` (`ms`) sensor for native HA History charts.
- **Config / Reconfigure / Reauth / Options (`config_flow.py`):** Uses `probatio` (`vol`), validates live credentials during setup/reauth/reconfigure, clears stale model overrides on provider switch, and triggers HA Reauth automatically on HTTP `401`/`403`.

---

## 3. Benchmarks

| Benchmark | Provider / Model | Score | Security Refusals | Median Latency |
|---|---|---:|---:|---:|
| Smart Assist 62-case eval (`eval/commands.yaml`) | Sarvam `deepseekv4.1-flash-1214` (Tier 0 + 1) | **60/62 (96.8%)** (0 wrong actions) | 100% | 447 ms |
| `home-assistant-datasets` (`assist-mini`, 41 tasks) | Sarvam `deepseekv4.1-flash-1214` (Tier 0 + 1) | **41/41 (100.0%)** | 8/8 (100%) | 515 ms |
| `home-assistant-datasets` (`assist`, 77 tasks) | Sarvam `deepseekv4.1-flash-1214` (Tier 0 + 1) | **71/77 (92.2%)** | 8/8 (100%) | 370 ms |
| `home-assistant-datasets` (`assist-mini`, 41 tasks) | OpenRouter `deepseek/deepseek-v4.1-flash-1214` (Tier 0 + 1) | **37/41 (90.2%)** | 8/8 (100%) | 699 ms |

*(Both `eval/run.py` and `eval/run_ha_datasets.py` are reproducible locally against any configured provider in `eval/.env`.)*
