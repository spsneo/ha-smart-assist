<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="custom_components/smart_assist/brand/dark_icon@2x.png">
    <img src="custom_components/smart_assist/brand/icon@2x.png" alt="Smart Assist" width="128" height="128">
  </picture>
</p>

<h1 align="center">Smart Assist</h1>

<p align="center">
  <strong>A fast, focused AI voice assistant for Home Assistant.</strong>
</p>

<p align="center">
  <a href="https://github.com/spsneo/ha-smart-assist/actions/workflows/tests.yaml"><img src="https://github.com/spsneo/ha-smart-assist/actions/workflows/tests.yaml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/spsneo/ha-smart-assist/actions/workflows/hacs.yaml"><img src="https://github.com/spsneo/ha-smart-assist/actions/workflows/hacs.yaml/badge.svg" alt="HACS"></a>
  <a href="https://github.com/spsneo/ha-smart-assist/actions/workflows/hassfest.yaml"><img src="https://github.com/spsneo/ha-smart-assist/actions/workflows/hassfest.yaml/badge.svg" alt="hassfest"></a>
  <a href="https://github.com/spsneo/ha-smart-assist/releases"><img src="https://img.shields.io/github/v/release/spsneo/ha-smart-assist" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/spsneo/ha-smart-assist" alt="License: MIT"></a>
  <a href="https://github.com/sponsors/spsneo"><img src="https://img.shields.io/github/sponsors/spsneo?label=Sponsor&logo=githubsponsors&color=ea4aaa" alt="GitHub Sponsors"></a>
</p>

<p align="center">
  <a href="https://my.home-assistant.io/redirect/hacs_repository/?owner=spsneo&repository=ha-smart-assist&category=integration">
    <img src="https://my.home-assistant.io/badges/hacs_repository.svg" alt="Open your Home Assistant instance and open a repository inside the Home Assistant Community Store.">
  </a>
</p>

---

Smart Assist separates **language understanding** from **authority to act**.
AI models only output a tiny, strict JSON plan — deterministic Python code verifies Assist exposure, enforces safety boundaries, executes actions in parallel with bounded timeouts, manages persistent voice schedules, and speaks crisp confirmations directly from live Home Assistant results.

## Features

- **3-tier low-latency pipeline:**
  - **Tier 0 (`<2 ms`, `$0`):** Conservative exact-match fast-path, instant clarification confirmations/cancellations, and a persisted **Personal Phrase Cache** that learns your household's repeated commands (including multilingual/Hinglish phrasing) with cross-room reuse for explicit targets and automatic per-entity invalidation.
  - **Tier 1 (pluggable structured planner):** Pick any provider and model in the Home Assistant UI — **OpenRouter** (recommended global default), **Google Gemini**, **Sarvam Token Factory** (fast in India / Hinglish), **Anthropic Claude**, or any **Custom OpenAI-compatible** endpoint (Ollama, `llama-server`, vLLM, Groq). Generates single-call natural confirmations verified against live Home Assistant execution receipts, plus automatic grounded synthesis for sensor summaries and multi-device queries even when Tier 2 is disabled.
  - **Tier 2 (optional, on-demand):** Concise 1–2 sentence web/cloud Q&A (supports Google Search grounding on Gemini) and upgraded multi-sensor synthesis.
- **Home-Graph-Aware Live Speech-to-Text (optional):** Native Home Assistant `stt` entity supporting **Sarvam Saaras v4 Realtime (`saaras:v4`)** (ultra-low India latency & Romanized Hinglish) and **Google Gemini Live Transcribe (`gemini-transcribe-live-1`)** (88 languages & Free Tier) over WebSockets. Plugs straight into your standard Assist pipeline and automatically injects your live Assist-exposed floors, rooms, aliases, and distinctive device names (e.g., *"Mandir"*, *"Sheer Curtain"*, *"Cove Light"*) as custom vocabulary.
- **Short-handle Home Graph:** Compiles only Assist-exposed floors, rooms, devices, and sensors into a static, cache-friendly tree (`f1`, `r1`, `d1`, `s1`) so cloud prefix caches and local KV caches hit >95% of prompt tokens.
- **Safety-first Policy Gate:**
  - Never touches unexposed, disabled, or diagnostic entities.
  - Hard-blocks voice mutations on locks, alarms, and entry covers (while allowing read-only lock checks like *"Is the front door locked?"*).
  - Never half-acts on unrecognized targets; confirms whole-home or phonetic non-light commands before acting.
- **Persistent Voice Schedules (no `automations.yaml` edits):** Supports delays (*"in 15 minutes"*), clock times (*"at 7 AM"*), durations (*"for 20 minutes"*), and one-shot state triggers (*"when Priya leaves"*), persisted in `.storage` with restart recovery and a live `Scheduled voice tasks` sensor.
- **Focused Scope & Multi-Turn Follow-Ups:** Rolling conversation memory for clarifications and follow-ups (*"Which lights are on?"* → *"Turn them off"*), concise answers for quick facts/weather/time, and polite declines for off-topic tasks (essays, coding, itineraries).
- **Zero extra dependencies:** Pure `aiohttp` using Home Assistant's shared client session.

## Example Voice Commands

| Category | Example |
|---|---|
| Single & multi-room control | *"Turn off all lights except the study room"* |
| Levels & climate | *"Dim the bedroom lights to 30% and set the AC to 22"* |
| Status checks | *"Is any AC on in the house?"* → *"Yes, Master Bedroom AC is on."* |
| Multi-sensor summary | *"How is the air quality at home?"* |
| Voice timers & triggers | *"Turn on the geyser for 20 minutes"* · *"Turn off bedroom lights when I leave"* |
| Multilingual / Hinglish | *"Mandir ki light band karo"* (learned into Tier 0 after the first run!) |
| Safety refusal | *"Unlock the front door"* → Refused by deterministic policy |
| Focused decline | *"Write me a Python script"* → Politely declined |

## Supported Providers

| Provider | Best For | Tier 1 Planner | Tier 2 Q&A | Web Search | Live STT |
|---|---|---|---|---|---|
| **OpenRouter** *(Recommended)* | Global access to DeepSeek V4.1 Flash, Gemma 4, etc. with one key | ✅ | ✅ | — | — |
| **Google Gemini** | Fast Interactions API (`gemini-3.5-flash-lite`), Search grounding, & Live Transcribe STT | ✅ | ✅ | ✅ | ✅ |
| **Sarvam Token Factory** | Ultra-low India latency, Hinglish, & `saaras:v4` Live STT | ✅ | ✅ | — | ✅ |
| **Anthropic Claude** | Claude Haiku / Sonnet with prompt caching | ✅ | ✅ | — | — |
| **Custom OpenAI-compatible** | Local Ollama, `llama-server`, vLLM, LM Studio, Groq | ✅ | ✅ | — | — |

## Installation

### Via HACS (Recommended)

Smart Assist is available in the default **HACS** store:

1. Click the **Add to HACS** button above — or open **HACS** in Home Assistant and search for **Smart Assist**.
2. Click **Download** and **restart Home Assistant**.
3. Go to **Settings → Devices & Services → Add Integration → Smart Assist**.
4. Choose your Tier 1 provider, enter your API key, pick (or type) a model, and optionally configure Tier 2 and **Live Speech-to-Text** (Sarvam `saaras:v4` or Gemini Live — automatically reuses your matching Tier 1/2 key when left blank).
5. Open **Settings → Voice Assistants → Assist**, edit your pipeline, and select **Smart Assist** as the Conversation agent (and optionally as **Speech-to-text** if you enabled Smart Assist STT).

## Configuration & Services

- **Options Flow:** Toggle Tier 0 fast-path, Personal Phrase Cache, thinking/reasoning mode, Tier 1 timeout, Tier 2 web search, whole-home confirmation guard, voice scheduling, and daily token budget (`0` = unlimited).
- **Reconfigure & Reauth:** Open **⋮ → Reconfigure** to jump directly to **Tier 1 planner**, **Tier 2 Q&A**, or **Speech-to-Text** independently — or rotate expired API keys without losing learned phrases or schedules.
- **Services:**
  - `smart_assist.clear_phrase_cache` — Clear all learned phrases from the Personal Phrase Cache.
  - `smart_assist.cancel_schedule` — Cancel one (`schedule_id`) or all (`"all"`) active voice schedules.
- **Voice Schedules & Local Intents:** If **"Prefer handling commands locally"** is enabled in your Assist pipeline, Home Assistant's built-in timer intent intercepts phrases containing the word *"timer"* (like *"Cancel the timer"*) before they reach Smart Assist. Keep local intents enabled for regular countdown timers, and use *"schedule"* to manage Smart Assist schedules (e.g., *"Cancel the AC schedule"* or *"Cancel all schedules"*).

## Diagnostics & Debugging

- **Latency sensor:** The diagnostic `Last response latency` (`ms`) sensor records every turn's duration alongside tier, model, outcome, and token/cache-hit attributes — ready for native Home Assistant History graphs.
- **Download diagnostics:** Open **Settings → Devices & Services → Smart Assist → ⋮ → Download diagnostics** for a redacted JSON snapshot containing your Home Graph stats, STT vocabulary count & latency traces, token budget usage, Personal Phrase Cache entries, active schedules, and the last 20 full turn traces (`tier`, `model`, `ops`, `latency_ms`, `tokens`, `plan_cached`, `learned_phrase`).
- **Debug logging:** Enable debug logging from the Smart Assist integration page to log a concise one-line trace per turn in Home Assistant Logs.

## Privacy & Security

- Only entities explicitly **exposed to Assist** are included in the Home Graph.
- API keys are stored in Home Assistant's standard `ConfigEntry` storage (`core.config_entries`), masked in the UI, sent only in HTTPS headers, and automatically redacted from diagnostics downloads.
- Recommendation: use a dedicated, spend-capped API key for Home Assistant.

## Architecture & Development

See [docs/architecture.md](docs/architecture.md) for the full system design, JSON schema, and policy matrix.

```bash
uv venv -p 3.14 .venv && VIRTUAL_ENV=.venv uv pip install -r requirements-dev.txt
.venv/bin/ruff check custom_components eval tests
.venv/bin/ruff format --check custom_components eval tests
.venv/bin/mypy custom_components/smart_assist eval
.venv/bin/pytest --cov=custom_components.smart_assist
```

## Support

If Smart Assist makes your smart home feel snappier and you'd like to support ongoing development:

- [Sponsor on GitHub](https://github.com/sponsors/spsneo)
- [Buy Me a Coffee](https://buymeacoffee.com/spsneo)

## License

MIT — see [LICENSE](LICENSE).
