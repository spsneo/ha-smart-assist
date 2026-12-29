# Smart Assist

A fast, focused AI voice assistant for Home Assistant.

Smart Assist separates **language understanding** from **authority to act**.
AI models only produce a compact, structured JSON plan — deterministic Python
code verifies Assist exposure, enforces safety boundaries, executes actions in
parallel, manages persistent voice timers/triggers, and replies crisply from
factual execution results.

## Highlights

- **3-tier low-latency pipeline:**
  - **Tier 0 (`<2 ms`, `$0`):** Conservative deterministic fast-path for exact
    commands, clarification confirmations/cancellations, and a persisted
    **Personal Phrase Cache** that learns your household's repeated phrasing
    (including Hinglish) with per-entity invalidation.
  - **Tier 1 (pluggable structured planner):** Choose any provider and model in
    the Home Assistant UI — **Sarvam Token Factory** (default:
    `deepseekv4.1-flash-1214`), **Google Gemini** (`gemini-3.5-flash-lite`),
    **OpenRouter**, **Anthropic Claude**, or any **Custom OpenAI-compatible**
    endpoint (Ollama, `llama-server`, vLLM, Groq).
  - **Tier 2 (optional, on-demand):** Concise cloud Q&A (with optional Google
    Search grounding on Gemini) and grounded multi-sensor summaries.
- **Short-handle Home Graph:** Compiles only Assist-exposed floors, rooms,
  devices, and sensors into a static, cache-friendly tree (`f1`, `r1`, `d1`,
  `s1`) for high prefix-cache hit rates and low token cost.
- **Safety-first Policy Gate:** Never half-acts on partial unknowns, hard-blocks
  voice mutations on locks, alarms, and entry covers (while allowing read-only
  lock checks), and confirms whole-home or phonetic non-light actions.
- **Persistent Voice Schedules:** Native `.storage`-backed delays, clock times,
  durations, and one-shot state triggers — without modifying `automations.yaml`.
  Includes a live `Scheduled voice tasks` sensor and cancel service.
- **Multi-step Q&A & Focused Scope:** Rolling conversation memory for natural
  clarifications/follow-ups, crisp 1–2 sentence answers for basic voice Q&A, and
  polite declines for off-topic tasks (essays, coding, itineraries).

## Installation (HACS)

1. Open **HACS** in Home Assistant → **Integrations** → menu (**⋮**) → **Custom repositories**.
2. Add `https://github.com/spsneo/ha-smart-assist` with category **Integration**.
3. Search for **Smart Assist**, install it, and restart Home Assistant.
4. Go to **Settings → Devices & Services → Add Integration → Smart Assist** and
   configure your Tier 1 (and optional Tier 2) provider and model.
5. Assign **Smart Assist** as the Conversation agent in
   **Settings → Voice Assistants → Assist**.

## Architecture

See [docs/architecture.md](docs/architecture.md) for the architecture spec,
JSON schema, policy matrix, and eval design.

## Development

```bash
uv venv -p 3.14 .venv && VIRTUAL_ENV=.venv uv pip install -r requirements-dev.txt
.venv/bin/ruff check custom_components eval tests
.venv/bin/ruff format --check custom_components eval tests
.venv/bin/mypy custom_components/smart_assist eval
.venv/bin/pytest --cov=custom_components.smart_assist
```
