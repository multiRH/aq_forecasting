# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Air-quality forecasting: multi-step CO2 forecasts per indoor monitoring station (features TEM, HUM, VOC; LSTM models in PyTorch; Optuna tuning; optional MLflow). The legacy `aq_edge` code, the root scripts `main.py` / `hyperparameter_optuna.py` and the notebook functions were **moved unchanged** into `src/aq_forecasting/` (only import paths and a `main(config=None)` wrapper changed); `main.py` in the repository root is the only new pipeline code; it stays **outside** `src/` so the package can be built and published on its own (no console script). A review found bugs that are **documented, not fixed**: see `docs/dev/design.md` ("Known issues", IDs H1–H7, M1–M13, L1–L9). Fix them in separate, focused changes, each with a test; never silently "improve" moved code while doing something else.

`.temp/` (git-ignored) still holds the original legacy project and the station data (`.temp/data/air/...`) plus a `.env`: never commit anything from `.temp/` and do not read or print the `.env`.

## Commands

Python 3.12, `uv`, src layout, build backend `uv_build`. Groups: `dev` (default) and `docs`. `torch` comes from the PyTorch CPU index (`[tool.uv.sources]`, not on macOS).

- `uv sync --all-groups`; `uv run pre-commit install` (pre-commit, commit-msg, prepare-commit-msg hooks)
- `uv run pre-commit run --all-files`: **the same checks CI runs** (ruff check/format, file checks, `uv lock --check`, pytest, both docs builds `--strict`). CI splits the hooks into jobs `lint`, `test (ubuntu-latest)`, `test (windows-latest)` and `docs`; these names are the required checks of the `protect-main` ruleset, so renaming a job blocks all PRs until the ruleset is updated (Settings → Rules).
- `uv run pytest`; one test: `uv run pytest tests/test_main.py::test_main_runs_steps_in_order_with_overrides`; `--no-cov` for speed
- `uv run python main.py --help`; e.g. `--steps prepare optuna --station UTEC --optuna.n_trials 20`
- Smoke run on the real data without touching the repo: `--prepare.consolidated_dir .temp/data/air/consolidated --prepare.processed_dir <scratch dir> --prepare.stations "[UTEC]"`; for Optuna also `--data.data_path <scratch>/{station}_processed_features.parquet --mlflow.enabled false --optuna.n_trials 1 --optuna.search_space.num_epochs.low 1 --optuna.search_space.num_epochs.high 2 --optuna.search_space.num_epochs.step 1` and run from a scratch cwd (Optuna, plots and the local MLflow server write relative to cwd; without `--mlflow.enabled false` a local MLflow server starts there): `uv run --project <repo> python <repo>/main.py --config <repo>/configs/config.yaml ...`
- `uv run mkdocs serve`: the documentation site (user guide + developer pages)
- `uv run python scripts/token_usage.py [--branch B]`: Claude Code token usage of a branch for the CHANGELOG

## Architecture

- **CLI** `main.py` (repository root, imports the package): `parse_args` takes `--config` (default `configs/config.yaml`) and `--steps` (`consolidate`, `prepare`, `optuna`, `train`); all other args go to `ConfigHandler(config, argv=rest)`, which adds one option per leaf config key (`--section.key VALUE`, YAML-parsed, leaf keys only), the alias `--station`, and `--best-params`. Steps dispatch through the `RUNNERS` dict; `prepare` loops over `prepare.stations` (logic of `data_processing.ipynb`: resample → `cleaning.process_outliers` → short gaps → medium gaps → `features.generate_features`), `optuna`/`train` call `training.hyperparameter_optuna.main(config)` / `training.train.main(config)` for `data.station`.
- MLflow: `main.py`'s `mlflow_tracking()` wraps the steps when `optuna`/`train` run and `mlflow.enabled`: uses `mlflow.tracking_uri` if set (remote server), else reuses a server healthy at `mlflow.server.host:port` (default `127.0.0.1:5000`), else starts `python -m mlflow server` (SQLite `mlruns/mlflow.db`, artifacts `mlartifacts/`, `--serve-artifacts`, log `mlruns/server.log`; ~50 s start on Windows) and stops its process tree at the end unless `mlflow.server.keep_running`. It sets `MLFLOW_TRACKING_URI` for the run and ignores (then restores) a value already in the environment; a `.env` value still wins inside `MLflowHandler` (M11), so it only warns. Tests replace `start_mlflow_server`/`mlflow_server_healthy` (`fake_server` fixture); never start a real server in tests.
- Data and model contract (`registry/schemas.py`, pydantic): `Measurement` (station data row: `timestamp`, `TEM`, `HUM`, `VOC`, `CO2`, `ICA`, units in the field descriptions), `ForecastRequest`/`ForecastResponse` (type hints of `CO2Forecaster.predict`: MLflow derives the signature from them and validates requests; no `from __future__ import annotations` in these modules), `ForecasterSpec` (features/target must be `Measurement` fields). The platform repo keeps their JSON Schema in `contracts/aq_forecasting/` (`uv run python scripts/export_schemas.py <folder>`): regenerate it there when the schemas change.
- Model registry (`src/aq_forecasting/registry/`, new code, fully linted): `train.py` registers a `CO2Forecaster` MLflow pyfunc (network state dict + `ForecasterSpec` JSON, also as model metadata `forecaster_spec` + pickled scaler, package via `code_paths`, pinned `pip_requirements`) as a new version of `mlflow.registry.model_name` (`aq-co2-{station}`) with alias `mlflow.registry.alias` (`challenger`) and lineage tags; the legacy hyperparameter name is the tag `model_key` (reuse when `training.force_retrain: false`). `predict([ForecastRequest])` takes `input_sequence_length` measurements `freq` apart (no gaps) and returns `ForecastResponse` (ppm, timestamps); the scaler scales column by column, so the target column is a placeholder. No stages; promotion = moving the alias `champion` (no `promote` step yet). Registry tests use a module-scoped SQLite store in a temp dir (`tests/test_registry.py`, ~1 min).
- Progress bars (tqdm): `Pipeline` over steps, per-station bars in `run_consolidate`/`run_prepare`, Optuna's own trial bar; `train` has none. Console logs go through `logging_redirect_tqdm`, which only reroutes loggers that already exist, so a new step must list its modules in `STEP_MODULES` and any `LoggerHandler(__name__)` it creates at run time in `STEP_RUNTIME_LOGGERS`. `--logging.progress false` disables the bars.
- **`ConfigHandler(argv=None)` parses `sys.argv`** (known issue M6): in notebooks, tests and library code always pass `argv=[]`.
- `datautils.preprocessing.prepare_data`: timestamp split (train ≤ `train_end` < val ≤ `val_end` < test), scaler fitted on train only, `create_sequences` by row position (does not respect time gaps: H2), DataLoaders.
- `utils.logging.LoggerHandler` writes `artifacts/<module>_<time>.log` at the repo root (path derived from `__file__`); module-level loggers create files at import.
- Module origins and the two duplicated names (`plot_dataframes`, `plot_distributions` in different modules) are listed in `docs/dev/design.md`.
- Notebooks in `notebooks/` contain no function definitions; they import from the package and use `../data/...` paths. Commit them with outputs cleared (outputs can contain station data).

## Platform (mrh_services)

The platform repo `multiRH/mrh_services` (MLflow server, forecaster, dashboard, ingestion) is developed separately. **Check it before developing**: the `SessionStart` hook (`scripts/platform_status.py`) fetches the clone at `../mrh_services` (or `MRH_SERVICES_DIR`) and lists recent `origin/main` changes to shared files; read them with `git -C ../mrh_services show origin/main:<path>`. That clone is the user's working copy: only `git fetch`, never switch, edit, commit or push there. Changes the platform needs go as notes into `.tmp/` (git-ignored), which the user forwards.

Shared files (a change on one side can break the other):

- Here: `src/aq_forecasting/registry/schemas.py` (the contract; mrh_services' daily `aq-contract.yml` downloads this one file and imports it alone with pydantic and pandas, so it must keep its path and import nothing from the package, torch or `__future__`: `tests/test_platform_status.py` checks), `src/aq_forecasting/__init__.py` (`__version__`, read by that sync), `registry/forecaster.py` (pyfunc I/O, metadata `forecaster_spec`), model name `aq-co2-{station}`, aliases `challenger`/`champion`, version tags.
- There: `contracts/aq_forecasting/` (pinned JSON Schemas, `SOURCE.json`), `projects/aq/project.yaml` (fields, model template `aq-{target}-{station}`, planned forecaster image `ghcr.io/multirh/aq-forecasting-forecaster` built FROM `mrh-services-forecaster`), `src/mrh_services/forecasting/` (`contract.py`, `server.py` re-resolves `@champion`, `scheduler.py`), `docs/`.

## Conventions

- The moved legacy modules (`src/aq_forecasting/{datautils,modelzoo,evaluation,utils,training}/*.py`) and `notebooks/*.ipynb` are exempt from ruff lint and format (`pyproject.toml`) to keep them as moved; new code (root `main.py`, `scripts/`, `tests/`) is fully linted (Google docstrings, line length 100). Remove a module from the exemption when refactoring it.
- Known bugs are pinned by `@pytest.mark.xfail(strict=True, reason="Known bug <ID>: ...")`; when fixing the bug, remove the marker (the strict xfail fails once the bug is fixed).
- Tests use synthetic data only (`tests/conftest.py::station_frame`); never real station data. `conftest.py` sets `MPLBACKEND=Agg` (the moved code calls `plt.show()`, which opens blocking windows) and disables MLflow telemetry (tests run offline). `main.py` also draws off-screen unless `visualization.show_plots: true`.
- Licensing: REUSE-compliant (`REUSE.toml` marks every file MIT, text in `LICENSES/MIT.txt`, checked by the `reuse` hook); a file under another licence (e.g. vendored code) needs its own `[[annotations]]` entry in `REUSE.toml`.
- Versions: bump `pyproject.toml`, `src/aq_forecasting/__init__.py` and `CITATION.cff` together (`tests/test_metadata.py` checks).
- Docs: one MkDocs site, `mkdocs.yml` (built-in `readthedocs` theme) → GitHub Pages only (no Read the Docs): `docs/index.md` + `docs/user/` (user guide for non-programmers, kept in step with the short user guide in `README.md`) and `docs/dev/` (architecture, design with mermaid via mermaid.js and `fence_div_format`, API via mkdocstrings). No Material features (tabs, content.code.copy). Root files are included with `--8<--` snippets, so their links must be absolute URLs.
- Prompts: every prompt is versioned in `.claude/prompts/<UTC date>.md` by the `UserPromptSubmit` hook (`scripts/log_prompt.py`, `.claude/settings.json`). Answers to Claude's multiple-choice questions are not captured by the hook: add them by hand before committing.
- Claude co-authorship: the prepare-commit-msg hook adds `Co-Authored-By: Claude` when `CLAUDECODE=1`.

## Git and PR workflow

- `.claude/settings.json` denies pushing to `main`, force pushes and remote branch deletion: work on a branch (`feat/…`, `fix/…`, `docs/…`, `refactor/…`, `chore/…`).
- Conventional Commits subjects (commit-msg hook; CI checks the PR title), signed off (`git commit -s`).
- **Before opening a PR**, update in the same branch: `.gitignore`, `CLAUDE.md`, `README.md`, `CHANGELOG.md` (entry under `[Unreleased]` plus a Development metrics row: PR, merge date, commits, `scripts/token_usage.py` output) and `docs/` when behaviour changes. Ask the user before pushing or opening the PR; never merge.
- Ask before deleting anything, including `git rm --cached`.
- Use `/data-check` when data flows change, `/eval-check` for model/data/threshold changes, `/release-check` before a PR.
