# Smart Assist (`smart_assist`) — Architecture

Smart Assist is a 3-tier AI voice assistant for Home Assistant built around one rule:
**models understand and propose; deterministic Python verifies, executes, and reports.**

## 1. The 3-tier pipeline

1. **Tier 0 — Exact Fast-Path + Personal Phrase Cache (`<2 ms`, `$0`):**
   - Resolves trivial pending clarification replies (`yes`, `no`, `cancel`).
   - Handles exact unambiguous commands against the compiled `HomeTree`.
   - Checks the **Personal Phrase Cache** (`normalized_utterance -> verified ops`),
     populated automatically whenever a self-contained, unambiguous Tier 1 command
     succeeds (and auto-invalidated when the home topology fingerprint changes).
   - Never guesses — any miss falls straight through to Tier 1 in `<2 ms`.

2. **Tier 1 — Single-Call Structured Planner (`~150–500 ms`):**
   - Pluggable over plain HTTP (`aiohttp`):
     - **Local (Apple Silicon Mac Mini):** Ollama / `llama-server` serving
       `gemma4:e4b` (default) or `gemma4:e2b` with strict JSON schema grammar
       and warm KV prefix caching.
     - **Cloud:** `gemini-3.5-flash-lite` via the Gemini Interactions API
       (`thinking_level: "minimal"`, structured JSON output, context caching) or
       `claude-haiku-4-5` via the Anthropic Messages API.
   - Reads a **static, cache-friendly Short-Handle Home Graph** (`r1`, `d1`, `s1`)
     at the top of the prompt (no live states, no timestamps), followed by a tiny
     dynamic per-turn suffix (`heard_in`, `now`, `schedules`, `turns`, `pending`,
     `utterance`).
   - Outputs one compact JSON `PlannerOutput` discriminated by `lane`:
     `home | clarify | qa | decline | refuse`.

3. **Deterministic Policy & Verification Gate (`<5 ms`):**
   - Validates every short handle (`r*`, `d*`, `s*`, `f*`) against the current
     `HomeTree` and expands handles back to real Home Assistant IDs.
   - Hard-blocks mutating actions on security domains (`lock`, `alarm_control_panel`,
     entrance `cover` such as doors/garages/gates); read-only checks are allowed.
   - Applies lenient vs strict risk rules:
     - **Lenient** (`off` on lights, read-only `state`/`sensors`/`list_timers`):
       phonetic STT recovery (`"manfire"` -> Mandir) proceeds and names what matched;
       partial unknown rooms execute the valid rooms and report what was skipped.
     - **Strict** (`on`, `toggle`, `brightness`, `position`, `fan_speed`, `climate`,
       `media`, non-light `off`, and any scheduled op): phonetic matches, unknown
       mentions, or disallowed whole-home targets **hold a `PendingPlan`** in
       session memory and ask a single clarifying question.
   - Validates schedule bounds (`1..86400` seconds) and trigger entities.

4. **Parallel Executor + Persistent Scheduler + Precision Responder:**
   - Executes independent verified ops concurrently and collects a factual
     `ExecutionReceipt`.
   - Persists delayed, duration, and one-shot state-triggered tasks in HA `.storage`
     (`async_track_point_in_time` / `async_track_state_change_event`), never
     mutating `automations.yaml`.
   - Formats routine confirmations and status replies deterministically in `0 ms`.
   - Uses **Tier 2** (optional cloud model, e.g. `gemini-3.5-flash-lite` with
     Google Search grounding) *only* for `qa` needing live web/world knowledge or
     rich multi-sensor summaries — strictly capped to 1–2 spoken sentences.
