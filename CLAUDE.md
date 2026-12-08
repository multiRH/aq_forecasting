# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Air-quality forecasting (multi-step CO2 forecasts per monitoring station from sensor time series). The package `src/aq_forecasting/` is still a scaffold: `main()` is a placeholder. Project tooling is in place (tests, pre-commit mirrored by CI, two docs sites, metadata files); the forecasting pipeline has not been ported yet.

`.temp/` (git-ignored) holds the **previous implementation, `aq_edge`**, which is the reference to port from. It also contains raw/processed station data (`.temp/data/air/...`) and a `.env`: never commit anything from `.temp/` and do not read or print the `.env`.

## Commands

Python 3.12, managed with `uv` (build backend `uv_build`, src layout). Groups: `dev` (default) and `docs`.

- `uv sync --all-groups`: install everything; `uv add <pkg>` / `uv add --group dev <pkg>` to add dependencies
- `uv run pre-commit install`: installs the pre-commit, commit-msg and prepare-commit-msg hooks
- `uv run pre-commit run --all-files`: **the same checks CI runs** (ruff check/format, file checks, `uv lock --check`, pytest, both docs builds with `--strict`)
- `uv run pytest`: tests with coverage; one test: `uv run pytest tests/test_package.py::test_main_prints_greeting`; `-m safety` for release-blocking invariant tests
- `uv run ruff check . --fix` and `uv run ruff format .`
- `uv run mkdocs serve` (user guide) / `uv run mkdocs serve -f mkdocs.dev.yml` (developer docs)
- `uv run python scripts/token_usage.py [--branch B]`: Claude Code token usage of a branch, read from the local transcripts, as a CHANGELOG line
- `uv run aq-forecasting`: console script → `aq_forecasting:main`

## Repository layout and tooling

- **Tests** in `tests/` (`pythonpath = ["."]`, so `scripts.*` and `setup_project` are importable). `tests/test_metadata.py` keeps `CITATION.cff`, `pyproject.toml`, `CHANGELOG.md`, `LICENSE` and `CONTRIBUTORS.md` consistent: bump versions in `pyproject.toml`, `src/aq_forecasting/__init__.py` (`__version__`) and `CITATION.cff` together.
- **Hooks**: all tools run as `repo: local` hooks via `uv run --frozen`, so versions come from `uv.lock`. CI (`.github/workflows/ci.yml`, Ubuntu + Windows) runs `pre-commit run --all-files` and checks the PR title with `scripts/check_commit_msg.py` (mirror of the commit-msg hook). New checks go into `.pre-commit-config.yaml`, not into the workflow.
- **Claude co-authorship**: `scripts/add_claude_coauthor.py` (prepare-commit-msg hook) appends `Co-Authored-By: Claude <noreply@anthropic.com>` when `CLAUDECODE=1`; don't add the trailer twice by hand if the hooks are installed (the hook skips duplicates anyway).
- **Docs**: two MkDocs Material sites sharing `docs/`. `mkdocs.yml` + `docs/user/` = user guide for non-programmers → GitHub Pages (`.github/workflows/pages.yml`). `mkdocs.dev.yml` + `docs/dev/` = architecture, set-up, usage, API reference (mkdocstrings, Google docstrings) → Read the Docs (`.readthedocs.yaml`). Root files (CHANGELOG, CONTRIBUTING, DISCLAIMER, CITATION, LICENSE, CONTRIBUTORS) are included with `--8<--` snippets, so links inside them must be absolute URLs (strict builds fail on relative ones).
- Ruff: line length 100, rules incl. pydocstyle (Google); `tests/` exempt from docstring rules.

## Legacy architecture (`.temp/`, to be ported)

Config-driven pipeline, settings in `.temp/config.yaml`: one `station` (e.g. `UTEC`, `PFM`, `PGB`, `PLIB`, `USAM`, `APLAN`, `MHH`), features `TEM/HUM/VOC`, target `CO2`; 36 input steps → 12 output steps; **temporal split by fixed timestamps** (`train_end_timestamp` < `val_end_timestamp`, test afterwards); scaler `standard|minmax|robust`; model `BaseLSTM` or `AttentionLSTM`; early stopping, ReduceLROnPlateau, grad clipping; `optuna.search_space` (maximise validation R²).

Flow: `datautils/consolidate_air_station_files.py` → `datautils/preprocessing.py::prepare_data` (load → split → scale on train → `create_sequences` → DataLoaders) → `modelzoo/lstm.py`, `modelzoo/model_factory.py` (`ModelFactory`, `EarlyStopping`) → `evaluation/metrics.py::calculate_horizon_metrics` → `utils/visualization.py`, `datautils/reporting.py`. Support: `utils/config.py` (`ConfigHandler`), `utils/logging.py` (`LoggerHandler`), `utils/mlflow_handler.py`. Entry points `.temp/main.py`, `.temp/hyperparameter_optuna.py`; `.temp/colab/` for Colab + Drive + MLflow. Porting needs `torch`, `scikit-learn`, `numpy`, `pyyaml`, `optuna`, `mlflow`, `scipy`, `seaborn` as runtime dependencies (not added yet).

## Target design (from `.claude/skills/` and `docs/dev/architecture.md`)

Build towards this layout instead of inventing another:
- `aq_forecasting.data` (`prepare_data`, `make_windows`), `aq_forecasting.forecast` (`latest_window`, `_check_representation`, `features_from_raw`), `helpers.Tracker` (optional MLflow; config, metrics and report files only, never raw series).
- `scripts/prepare_data.py`, `scripts/train.py` (`--station`), `main.py` (forecast or refusal code in `outputs/forecasts/*_refused.json`).
- Invariants with release-blocking tests (marker `safety`) in `tests/test_data.py` / `tests/test_forecast.py`: **INV-1** no leakage (fixed UTC cut-offs, train-only scalers, windows never cross a split or time gap, past-only features, tuning on validation only); **INV-4** a forecast uses only a complete, contiguous, latest window with the checkpoint's feature config and cleaning bounds.
- Evaluation per horizon (1–12) and per station against a **persistence baseline** (skill score > 0). Runs in `outputs/runs/{STATION}_{time}/` (git-ignored); committed summaries in `reports/eval/{STATION}/latest/` and `reports/eval/history.csv`; checkpoints carry `config_hash`, `representation_hash`, `data_hash`, `weights_hash`, `git_commit`.
- Station data stays outside the repository (paths only from the config).

Use `/data-check` when data flows change, `/eval-check` for model/data/threshold changes, `/release-check` before a PR.

## Git and PR workflow

- `.claude/settings.json` denies pushing to `main`, force pushes and remote branch deletion: work on a branch (`feat/…`, `fix/…`, `docs/…`, `chore/…`).
- Conventional Commits subjects (enforced by the commit-msg hook and the PR-title check), signed off (`git commit -s`).
- **Before opening a PR**, update in the same branch: `.gitignore`, `CLAUDE.md`, `README.md` and `CHANGELOG.md` (entry under `[Unreleased]` plus a Development metrics row: PR, commits, output of `scripts/token_usage.py`). Also update `docs/user` / `docs/dev` when behaviour changes. Ask the user before pushing or opening the PR; never merge.
- Ask before deleting files, including `git rm --cached`.
