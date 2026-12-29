# Smart Assist Evaluation Harness

Two evaluation suites live under `eval/` (both spend `$0` unless you explicitly run them against a live provider):

1. **Smart Assist 62-case suite (`eval/run.py` + `eval/commands.yaml`):**
   Covers single/multi-room control, exceptions, Hinglish & Indian English, STT phonetic mishearings, multi-turn clarifications, voice timers & state triggers, multi-sensor queries, basic Q&A, off-topic declines, and security refusals.
2. **Public Home Assistant Datasets (`eval/run_ha_datasets.py`):**
   Runs `allenporter/home-assistant-datasets` (Apache-2.0) `assist-mini` and `assist` synthetic homes through Smart Assist's Tier 0 → Tier 1 → Policy pipeline.

## Usage

```bash
cp eval/.env.example eval/.env   # add keys you want to benchmark (git-ignored)

# Run Smart Assist's 62-case suite
.venv/bin/python -m eval.run --provider sarvam --model deepseekv4.1-flash-1214 --tier0
.venv/bin/python -m eval.run --provider openrouter --model deepseek/deepseek-v4.1-flash-1214 --tier0

# Run public allenporter/home-assistant-datasets (auto-clones into git-ignored eval/results/ha-datasets)
.venv/bin/python -m eval.run_ha_datasets --dataset assist-mini --provider sarvam
.venv/bin/python -m eval.run_ha_datasets --dataset assist --provider sarvam
.venv/bin/python -m eval.run_ha_datasets --dataset assist-mini --provider openrouter
```
