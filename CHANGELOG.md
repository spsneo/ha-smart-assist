# Changelog

All notable changes to **Smart Assist** will be documented in this file.

## [0.4.3] - 2027-01-02

### Added
- Include the actual generated `stt.vocabulary` term list in **Download diagnostics** (empty list when STT vocabulary biasing is disabled) so you can inspect the exact terms sent to Gemini or Sarvam.

### Changed
- **Crisper room replies when some devices are already on/off:** When at least one target succeeds and any remaining targets are already in the requested state (with zero failures, unavailable, or unconfirmed entities), Smart Assist now speaks the concise `ok_reply` or grouped room reply (*"Turned off the living room lights."*) instead of listing every already-off device separately. All-already requests still report *"already off/on"*.

## [0.4.2] - 2027-01-02

### Added
- **Toggleable STT vocabulary biasing** (`Enable Home Graph vocabulary biasing (STT)` in **Configure / Options**, on by default): lets you turn off custom vocabulary biasing anytime with zero restart to compare pure STT vs. Home-Graph-biased STT.

### Changed
- **Unbiased Home Graph vocabulary (`build_home_vocabulary`):** Strips room-name prefixes from device and sensor names so every room appears exactly once with equal weight (preventing large rooms like *Living Room* from dominating STT biasing or crowding out other rooms' devices past the 50/100-term cap).

## [0.4.1] - 2027-01-02

### Fixed
- **Gemini Live STT (`gemini-transcribe-live-1`) 8-second trailing-silence hang:** Track Gemini's `voiceActivity` (`ACTIVITY_START` / `ACTIVITY_END`) alongside `generationComplete` so already-finalized transcripts return immediately (`~0 ms`) when a satellite finishes streaming trailing silence instead of waiting the full 8-second timeout, and pure-silence accidental wakes exit cleanly in `<1 s` instead of timing out with `stt-stream-failed`.

## [0.4.0] - 2027-01-02

### Added
- **Sarvam `saaras:v4` Realtime WebSocket STT** in `stt.smart_assist` alongside Gemini Live Transcribe:
  - Streams raw 16 kHz / 8 kHz binary PCM frames to `wss://api.sarvam.ai/speech-to-text-realtime/ws` in `codemix` + `auto` language mode (`~90 ms` connect, `~120–150 ms` finalization from India, clean Romanized Hinglish).
  - Automatically injects up to **50 sanitized Home Graph `keyterms`** (floors, rooms, aliases, and distinctive device names like *Mandir* and *Sheer Curtain*) and reuses your existing Sarvam Tier 1/2 API key when left blank.
- **Direct Reconfigure Menu & Single-Form STT Setup**:
  - Clicking **⋮ → Reconfigure** now opens a direct 3-item menu (**Tier 1 planner**, **Tier 2 Q&A & summaries**, **Speech-to-Text**) so you can update STT (or Tier 1/2) independently without stepping through unrelated forms.
  - Speech-to-Text configuration is now a single form (provider, optional API key, optional model) that automatically clears old provider credentials/models when switching STT providers and preserves unrelated Options overrides.

## [0.3.0] - 2027-01-02

### Added
- **Home-Graph-Aware Live Speech-to-Text (`stt.smart_assist`)** powered by **Google Gemini Live Transcribe (`gemini-transcribe-live-1`)** over pure `aiohttp` WebSockets (zero extra dependencies):
  - Plugs directly into Home Assistant's standard Assist voice pipeline alongside `conversation.smart_assist`.
  - Automatically builds a prioritized custom vocabulary (`build_home_vocabulary`) from Assist-exposed floors, rooms, aliases, and distinctive device names (e.g. *Mandir*, *Sheer Curtain*, *Cove Light*, *Track Light*) and injects it into every audio stream.
  - Supports both 16 kHz and 8 kHz mono PCM, real-time streaming partials (`async_process_audio_stream_with_progress`), multilingual auto-detection & code-switching across 90+ BCP-47 languages, WAV header stripping, mid-sentence pause handling, and strict timeouts/cancellation cleanup.
  - Optional setup step in Config & Reconfigure flows with live WebSocket validation and automatic reuse of an already-configured Tier 1 or Tier 2 Gemini API key; selectable STT model in Options flow.
  - Redacted `stt_api_key` and STT latency/vocabulary diagnostics block in **Download diagnostics**.

## [0.2.3] - 2027-01-02

### Changed
- Send compiled room handles (e.g. `r13`) instead of raw Home Assistant `area_id` values in `heard_in` so renamed areas (like `office` → `Study Room`) never trigger false `unknown` room prompts.
- Increased climate state-confirmation wait limit from `5 s` to `8 s` (still returning immediately once state updates) to accommodate slower cloud integrations such as Tuya.
- Disambiguate duplicate device names across rooms (e.g. `"Living Room Track Light"` vs `"Kids Room Track Light"`) in both phonetic confirmation prompts and deterministic replies.
- Strengthened Tier 1 prompt rules to ask for clarification on vague schedule times (*"tonight"*, *"later"*) and never emit `lane: "clarify"` without a pending clarification.

### Fixed
- Use `async_update_and_abort` in Reauth and Reconfigure flows so Home Assistant reloads the config entry once via the update listener instead of scheduling a duplicate reload.
- Honor explicit `picked` entity/room handles when the planner emits `clarify` with `res: "confirm"`.
- Close the microphone (`continue_conversation: false`) instead of looping when `lane: "clarify"` arrives with no pending plan (such as accidental wake-ups).
- Preserve Unicode combining marks in `normalize_utterance()` so Hindi/Devanagari and other Indic scripts normalize cleanly in Personal Phrase Cache.
- Ignore wake-word phrases and overly long utterances (`>10` words) in Personal Phrase Cache, and evict a freshly learned phrase if the user corrects it on the next turn.
- Format scheduled `media` tasks cleanly (e.g. `"Stop Study Room media players at 9:00 PM"` instead of `"Update ..."`).

## [0.2.2] - 2026-12-31

### Security
- Reconfigure now clears stored API key, base URL, and model whenever switching Tier 1 or Tier 2 providers so credentials from the old provider can never be sent to or saved for a different provider.
- Optional API key fields (Custom OpenAI-compatible provider) now use `description={"suggested_value": ...}` instead of `default=...`, ensuring that clearing the field actually clears the stored key (including when changing only the base URL).

### Fixed
- `answer_local_ha_data` now uses only Assist-exposed `weather.*` entities instead of falling back to unexposed weather entities.

## [0.2.1] - 2026-12-31

### Added
- Climate state confirmation after power and mode commands (`set_hvac_mode`, `turn_on`, `turn_off`): waits briefly (up to 5 s, returning immediately when state matches) and reports truthfully (*"still shows off"*) without speaking `ok_reply` or caching the phrase if the entity does not confirm the change.
- Diagnostic traces now include the verbatim Tier 1 JSON (`raw_plan`), climate `temp`/`mode`, and per-entity execution `outcomes`.

### Changed
- Schedule replies now consistently refer to Smart Assist tasks as **schedules** (never *timers*) and suggest phrases like *"Say 'cancel the AC schedule' to cancel it."* that bypass Home Assistant's local timer intent when *"Prefer handling commands locally"* is enabled.

### Fixed
- Climate commands setting both an HVAC mode and temperature now call `climate.set_hvac_mode` first and `climate.set_temperature` second (fixing Tuya and other integrations that ignore `hvac_mode` inside `set_temperature`), both immediately and from schedules, with partial-failure reporting if only the second call fails.
- Policy Gate now asks for confirmation before creating a climate clock-time schedule when the planner fabricates a temperature from the clock time or when STT produces a bare 24-hour `HH:MM` (such as `"20:04"`) with no separate temperature, while continuing to schedule clear requests like *"Set the AC to 24 at 8 PM"* or *"Turn on the AC heating at 8 PM"* immediately.

## [0.2.0] - 2026-12-30

### Added
- Original flat 2D paper-and-ink brand icons (`icon.png`, `icon@2x.png`, `dark_icon.png`, `dark_icon@2x.png`) under `custom_components/smart_assist/brand/`.
- Single-call Tier 1 `ok_reply` / `fail_reply` natural responses (cached in Personal Phrase Cache) for clean control/schedule receipts and single-device yes/no state checks, plus automatic grounded 2nd-pass synthesis on Tier 1 for subjective sensor summaries and multi-device Tier 1 state queries even when Tier 2 is disabled.
- Cached compiled `HomeTree` + static `system_prompt` in memory (auto-invalidated on HA area/floor/entity/device/exposure updates), dropping Tier 0 latency from ~27 ms to `<2 ms`.
- Cross-room Personal Phrase Cache lookups for explicit commands (while keeping `heard_in` phrases strictly room-scoped) and alias deduplication in the Home Graph prompt.
- Surgical multi-turn follow-up memory on state queries (stores only active/matching entities so *"Is any AC on?"* → *"Turn it off"* targets only the active AC), `temperature`/`brightness_pct` included in 2nd-pass state summaries, and unambiguous single-percentage recovery for `media` `vol_set`.
- Diagnostic `Last response latency` sensor (`ms`, `EntityCategory.DIAGNOSTIC`) with tier, model, outcome, and token/cache attributes for native HA History graphing.
- Polished `README.md`, `CHANGELOG.md`, and GitHub issue templates.

### Changed
- Set **OpenRouter** as the recommended default Tier 1 provider (keeping Google Gemini, Sarvam Token Factory, Anthropic Claude, and Custom OpenAI-compatible in the selector).
- Multi-room and generic-name status/control replies now include the Home Assistant area name (e.g. `"Yes, Master Bedroom AC is on."` instead of `"Yes, AC is on."`).
- Removed `ignore: "brands"` from the HACS validation workflow now that local `brand/` assets are included.

### Fixed
- Air purifiers exposed under the `climate` domain (such as `dyson_local` `"Air Purifier Mode"`) are now classified as `air_purifier` instead of `climate`, preventing them from appearing in AC queries.
- Utterances starting with `"which "` / `"what "` or `"how many "` now infer the matching query shape when omitted by the planner.
- Personal Phrase Cache keeps implicit local room commands and shared generic device names strictly scoped to the originating room even if Tier 1 omits `match="heard_in"`.

## [0.1.1] - 2026-12-30

### Added
- Native Home Assistant **Download diagnostics** (`diagnostics.py`) with redacted API keys, Home Graph stats, PhraseCache entries, active schedules, and the last 20 turn traces.
- Per-turn `DEBUG` trace logging.

### Changed
- Room-named status replies, concise unavailable summaries for 3+ offline devices, and truthful all-unavailable responses.
- Stripped leading/duplicate whitespace from Home Assistant entity, room, and floor names before TTS output.

## [0.1.0] - 2026-12-29

### Added
- Initial release of Smart Assist: 3-tier hybrid voice pipeline (Tier 0 fast-path + persisted Personal Phrase Cache, pluggable Tier 1 structured planner, optional Tier 2 Q&A & grounded sensor summaries), deterministic Policy Gate, parallel bounded-timeout Executor, persistent `.storage` VoiceScheduler, active-schedules sensor, and Config/Reconfigure/Reauth/Options flows.
