# Smart Assist — Engineering Rules

- **Domain:** `smart_assist`; all integration code lives in `custom_components/smart_assist`.
- **Separation of concerns:** `core/` modules (`home_tree`, `schema`, `tier0`, `policy`, `session`) must stay free of Home Assistant runtime imports so they can be tested and benchmarked offline at full speed.
- **Zero extra runtime dependencies:** Providers talk over HTTP using Home Assistant's shared `aiohttp.ClientSession` (no heavy cloud SDKs in `manifest.json`).
- **Models plan; Python decides and acts:** Never let a model call Home Assistant services directly. Every `PlannerOutput` goes through `core/policy.py` before execution.
- **Never half-act:** An entire plan passes verification before any side effect fires.
- **Zero-wrong-action eval gate:** Every change to prompts, schemas, or policy rules must be benchmarked with `eval/run.py` targeting **0 wrong actions**.
- **Schemas use `probatio`** (`import probatio as vol`) for Home Assistant 2026.11+.
- **Tests spend `$0`:** Unit tests mock every network call. Only `eval/run.py` calls live local/cloud models.

## Verification

```bash
.venv/bin/ruff check custom_components eval tests
.venv/bin/ruff format --check custom_components eval tests
.venv/bin/mypy custom_components/smart_assist eval
.venv/bin/pytest --cov=custom_components.smart_assist --cov-report=term-missing
```
