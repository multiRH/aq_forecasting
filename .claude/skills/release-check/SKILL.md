---
name: release-check
description: Checklist before opening a pull request or cutting a release - tests, lint, types, security, licences, docs, changelog with metrics, pinned versions, real-component smoke test. Use when the user asks to finish a feature, open a PR, or release.
---

# Release check

Report each step as PASS, FAIL (with output) or SKIPPED (with reason). Do not open the PR until every step is PASS or the user accepts the exceptions.

## 1. Branch and commits
- The branch is up to date with the main branch; no merge conflicts.
- Commits follow Conventional Commits and are signed off (`git commit -s`).
- `git status` is clean; no scratch files, raw transcripts, data dumps or secrets staged (`git diff --cached --stat`).

## 2. Quality gates (same as CI)
This project's commands (CI: `.github/workflows/ci.yml`):
- `uv sync --frozen` (lock file current)
- `uv run ruff check .` and `uv run ruff format --check .`
- `uv run pytest` (the invariant tests INV-1 to INV-5 in `tests/test_data.py` and `tests/test_forecast.py` are release-blocking)
- `uv run --group docs mkdocs build --strict`
- Not adopted yet (see `docs/development/principles.md`): type check, security/licence lint, secret scan, dependency audit. Report them as SKIPPED.

- Tests: full suite, plus the release-blocking markers (`safety`/`privacy`, `security`).
- Every bug fixed in this change has a regression test.
- Lint, format check, type check, security lint, licence/SPDX lint, secret scan, dependency audit.
- Strict docs build.

## 3. Models, data and configs
- Model, dataset and config/prompt versions changed in this PR are pinned (digest / hash / version) and recorded.
- If a model, its data or a threshold changed: `/eval-check` was run and the report is committed.
- Real-component smoke test run once (real model, real data loader); the result is reported honestly, including latency on the target hardware.
  Here: `uv run scripts/prepare_data.py`, `uv run scripts/train.py`, `uv run main.py` on the real station data; report the test RMSE vs persistence, seconds per epoch, and the forecast or refusal code.

## 4. Documentation
- README and `CLAUDE.md` (status, commands) are current.
- CHANGELOG has an entry for this change, ending with development metrics (commits, hours, AI-assistant cost).
- Doc gate: a change to model calls, data handling or thresholds is accompanied by the risk register, the model/system card, or a new ADR.
- New decisions are ADRs; generated docs are regenerated, not hand-edited.

## 5. Hand-off
- Show the user a summary: what changed, test results, known limits, open questions.
- **Ask before pushing and before opening the PR.** Never merge; the user merges.
