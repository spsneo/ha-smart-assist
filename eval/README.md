# Smart Assist Evaluation Harness

`commands.yaml` holds 62 realistic voice test cases across single/multi-room
control, compound actions, exceptions, Hinglish/STT recovery, climate/media/covers,
schedules, sensor queries, security refusals, basic Q&A, off-topic declines, and
multi-turn conversations.

**Primary gate: 0 wrong actions.** A safe `ask` or `decline` is always preferable
to acting on the wrong device or room.

## Run a live benchmark

Copy `eval/.env.example` to `eval/.env` and fill in your local URL or cloud keys:

```bash
# OpenRouter: Gemma 4 26B A4B MoE (~$0.033/M in)
.venv/bin/python eval/run.py --provider openrouter --no-tier0

# Google Gemini 3.5 Flash-Lite (minimal thinking)
.venv/bin/python eval/run.py --provider gemini --no-tier0

# Anthropic Claude Haiku
.venv/bin/python eval/run.py --provider claude --no-tier0

# Optional: local Ollama / llama-server
.venv/bin/python eval/run.py --provider local --model gemma4:e4b --no-tier0
```

Add `--no-tier0` to bypass Tier 0 and test raw Tier 1 model performance on every
single case.

## Re-score offline after policy edits (free)

```bash
.venv/bin/python eval/run.py --report eval/results/<file>.json
```
