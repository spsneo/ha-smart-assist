# Contributing to Smart Assist

Thanks for helping improve **Smart Assist**!

## Development Setup

Smart Assist targets **Home Assistant 2026.11+** on **Python 3.14** and keeps zero extra runtime dependencies (`requirements: []` in `manifest.json`).

```bash
uv venv -p 3.14 .venv
VIRTUAL_ENV=.venv uv pip install -r requirements-dev.txt
```

## Quality Checks

Before opening a pull request, make sure formatting, linting, strict typing, and tests all pass:

```bash
.venv/bin/ruff format --check custom_components eval tests
.venv/bin/ruff check custom_components eval tests
.venv/bin/mypy custom_components/smart_assist eval
.venv/bin/pytest --cov=custom_components.smart_assist --cov-report=term-missing
```

All unit tests run offline (`$0` API cost) by mocking HTTP responses.

## Evaluation Harness

See [eval/README.md](eval/README.md) for running live provider benchmarks against both Smart Assist's built-in suite and `home-assistant-datasets` (`assist-mini` / `assist`). Never commit `eval/.env` or `eval/results/`.

## Releases

1. Update `"version"` in `custom_components/smart_assist/manifest.json` and add a matching `## [X.Y.Z] - YYYY-MM-DD` section to `CHANGELOG.md`.
2. Commit and push to `main` (wait for `Tests`, `HACS`, and `hassfest` CI checks to pass).
3. Tag and push:
   ```bash
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```
   The `Release` workflow validates the tag against `manifest.json`, runs all checks, extracts the section from `CHANGELOG.md`, and publishes the GitHub Release (tags with `-beta` / `-rc` are automatically marked as pre-releases for HACS beta testers).
