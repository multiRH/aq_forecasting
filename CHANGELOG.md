# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

Every pull request adds its changes under **[Unreleased]** and one line to
**Development metrics**, with the PR number, the merge date (the expected date when the PR is opened; correct it
if the merge is later), the number of commits and the AI
token usage printed by `uv run python scripts/token_usage.py` (run it on the PR
branch). Add the cost reported by `/cost` in Claude Code if you track it.

## [Unreleased]

### Added
- Forecaster image for the mrh_services platform (`Dockerfile`,
  `ghcr.io/multirh/aq-forecasting-forecaster:<commit>`): the platform's generic forecaster
  image plus the new `serve` dependency group (PyTorch CPU, scikit-learn, numpy) at the
  versions of `uv.lock`; no model inside. The workflow `forecaster-image.yml` builds the
  platform's base image from mrh_services at a pinned commit, builds the image, checks that
  a model packaged as registered loads and predicts in it without network
  (`scripts/forecaster_image_smoke.py`) and pushes it from `main` only.
- `registry.versions.forecaster_model` (what a registered model contains, used by
  `register_forecaster`) and `save_forecaster` (the same model as a folder).
- `scripts/platform_status.py`, a Claude Code `SessionStart` hook: fetches a local clone
  of the platform repo `mrh_services` (never touching its branch or files) and reports
  its recent changes to the files shared with aq_forecasting and the contract version it
  pinned; `CLAUDE.md` lists the shared files. A test keeps `registry/schemas.py`
  importable on its own (pydantic and pandas only), as the platform's contract sync
  requires.
- `promote` step (`aq_forecasting.registry.promotion`): the challenger and the champion
  of `aq-co2-<station>` forecast the same gap-free windows of held-out data (after both
  models' validation period) through the registered models; MAE and RMSE per horizon in
  ppm, compared with the persistence baseline. The challenger becomes `champion` if it
  beats persistence, improves the champion by `promotion.min_improvement` (2 %) and
  stays under `promotion.max_mae_ppm`, and only with `--promotion.apply true`; the
  evaluation is always recorded as `promotion_*` tags on the version.
- `publish` step (`aq_forecasting.registry.publish`): copies one model version (the local
  `challenger` or `publish.version`; weights, scaler, spec and code, about 1 MB) from the
  local MLflow server to the platform's (`publish.target_uri`) as `challenger`, with its
  lineage tags and `source_*` tags pointing back to the local version and run. Experiments
  (plots, data copies, about 26 MB per training run) stay local; the user guide explains
  the workflow, running from the project folder and backing up `mlruns/` and `mlartifacts/`.
- Model registry for the platform (`aq_forecasting.registry`): `train` registers a
  self-contained MLflow pyfunc (network, fitted scaler, feature settings, package code,
  pinned requirements) as a new version of **one model per station**,
  `mlflow.registry.model_name` (`aq-co2-{station}`), with the alias `challenger` and
  lineage tags (git commit, package version, data window, split dates, hyperparameter
  key). `predict` takes the last window of measurements and returns the forecast in ppm.
- Pydantic data and model contract (`aq_forecasting.registry.schemas`): `Measurement`
  (a station reading with units and ranges), `ForecastRequest` / `ForecastResponse` (the
  typed input and output of the registered model; MLflow builds the signature from them
  and validates requests), `ForecasterSpec` (stored with each model and as model
  metadata). `scripts/export_schemas.py` writes their JSON Schema for the platform.
- `visualization.show_plots` (default false): `main.py` draws plots off-screen, so the
  `train` step no longer opens a window per plot and waits for it to be closed.
- GitHub Pages enabled for the user guide (source: GitHub Actions, deployed from `main`).
- Progress bars in `main.py`: steps, stations (`consolidate`, `prepare`) and Optuna trials;
  log lines routed through tqdm; `logging.progress` turns them off.
- Pipeline CLI `main.py` in the repository root (outside the package, `uv run python main.py`): steps `consolidate`, `prepare`,
  `optuna`, `train`; settings from `configs/config.yaml`, any value overridable on the command
  line; logging level and name from the config.
- Legacy code moved unchanged into the package: `aq_edge` modules (`datautils`, `modelzoo`,
  `evaluation`, `utils`), the root scripts (`training/train.py`, `training/hyperparameter_optuna.py`)
  and the notebook functions (`datautils/cleaning.py`, `features.py`, `exploration.py`,
  `station_processing.py`, `utils/visualization.plot_dataframes`).
- Notebooks in `notebooks/` importing from the package (no function definitions, outputs cleared).
- Runtime dependencies: torch (CPU index), numpy, scikit-learn, pyyaml, scipy, seaborn,
  statsmodels, optuna, mlflow, tqdm, openpyxl (XLSX exports in the consolidate step).
- Developer docs: design doc with mermaid diagrams and the list of known issues; rewritten
  architecture page; API reference for all modules. User guide describes the real steps.
- Prompt versioning: `.claude/prompts/` and the `UserPromptSubmit` hook `scripts/log_prompt.py`.
- Tests for `main.py`, cleaning, features, preprocessing, models, metrics, config, Optuna helpers,
  station processing and the prompt hook; `xfail` tests pin known bugs H6 and M9.
- Project files: MIT `LICENSE`, `CITATION.cff`, `CONTRIBUTORS.md`, `CONTRIBUTING.md`,
  `DISCLAIMER.md`, this changelog and a pull-request template.
- Documentation: user guide for GitHub Pages (`mkdocs.yml`, `docs/user/`) and developer
  documentation with API reference for Read the Docs (`mkdocs.dev.yml`, `docs/dev/`,
  `.readthedocs.yaml`).
- Quality gates: pre-commit hooks (ruff, formatting, file checks, `uv.lock` check, pytest,
  strict docs builds, Conventional Commits) mirrored by the GitHub Actions CI workflow;
  Pages deployment workflow.
- Scripts: `check_commit_msg.py`, `add_claude_coauthor.py` (adds the Claude co-author
  trailer to commits made from Claude Code), `token_usage.py` (token usage per branch).
- Tests for the package entry point, `setup_project.py`, the scripts and the metadata files.

- `main.py` provides an MLflow tracking server for `optuna` and `train`: `mlflow.tracking_uri`
  if set (remote server), else a local server on `127.0.0.1:5000`, reused or started for the run (SQLite
  metadata in `mlruns/mlflow.db`, artifacts in `mlartifacts/`) and stopped at the end unless
  `mlflow.server.keep_running`; settings `mlflow.server.*`. An `MLFLOW_TRACKING_URI` already
  in the environment is ignored (a leftover value used to send runs to an old server); a
  `.env` entry is reported with a warning.

- README badges: license, REUSE, project status (WIP), CI, docs, Python, uv, Ruff, pre-commit,
  Conventional Commits, citation.
- REUSE compliance: `REUSE.toml` (all files MIT, multiRH project), `LICENSES/MIT.txt` and a
  `reuse lint` pre-commit hook (part of the CI `lint` job).

### Changed
- `CLAUDE.md`: the contract with mrh_services is agreed per project and changed only on
  request, never by a scheduled sync; `registry/schemas.py` still stays importable on its
  own for a sync run by hand.
- **Breaking for registered models:** the forecaster pyfunc takes the platform's
  project-neutral `frame` input (mrh_services `MODEL_INPUT=frame`): a DataFrame with the
  step times as index and one column per feature, returning one column (`CO2`, ppm)
  indexed by the forecast times. The signature lists the features (MLflow refuses a
  missing one), every row is still checked against `Measurement`, and the metadata
  `model_input: frame` marks the convention. `promote` builds the same frames and refuses
  versions registered before (retrain them); `evaluate_and_promote` lost its unused
  `station` argument. The contract is split by ownership: the platform owns the request,
  response, `ModelSpec`, naming and aliases; this project owns `Measurement` and
  `ForecasterSpec`.
- The image smoke test sends a platform `ForecastRequest` through mrh_services' own
  generic `Forecaster` inside the image (`--platform` in CI), and the base image is built
  from mrh_services `18a7c5a`.
- The `tracking` test fixture clears MLflow's active experiment between test modules
  (running `test_registry.py` before another registry module failed with "No Experiment
  with id=1").
- `CLAUDE.md` no longer describes the removed `.temp/` folder (station data lives in
  `data/air/`); `.tmp/` is git-ignored and holds handoff notes for `mrh_services`.
- `train` no longer registers every model as "Production" under a name per
  hyperparameter set; MLflow stages are deprecated. Promotion moves the alias `champion`
  (known issue M10 partly fixed). The reuse check (`training.force_retrain: false`)
  looks up the tag `model_key` in the station's model.
- Tests: plots are drawn off-screen (`MPLBACKEND=Agg`) and MLflow telemetry is off.
- CHANGELOG: the Development metrics table has a merge date column.
- Documentation: one site on GitHub Pages in the Read the Docs layout, with a user guide
  and a developer section (API reference included); a short user guide in the README.
- CI split into the jobs `lint` (with the PR-title check), `test (ubuntu-latest)`,
  `test (windows-latest)` and `docs`, the required checks of the `protect-main` ruleset.
- `mkdocs<2` in the `docs` group: MkDocs 2.0 does not work with the current themes and plugins.
- Developer docs use the classic Read the Docs layout (MkDocs' built-in `readthedocs` theme);
  mermaid diagrams are rendered by mermaid.js. The user guide keeps Material.
- Read the Docs installs only the `docs` group; griffe's unknown-parameter and missing-type
  warnings are off, so the strict developer docs build passes with the moved legacy docstrings.
- The `aq-forecasting` console script and the placeholder `aq_forecasting.main()` greeting are
  removed; `src/aq_forecasting` holds only the library.
- Moved legacy modules and notebooks are exempt from ruff until refactored.
- `prepare.raw_dir` defaults to `data/air/raw`; the prepare step stops with a clear message when
  `prepare.consolidated_dir` does not exist.
- `.gitignore` also covers `artifacts/`, `plots/`, `*.db`, `*.npy`, `*.pkl`.
- `.gitignore` covers secrets, `.temp/`, data, run outputs, caches and doc builds.
- `.claude/settings.local.json` is no longer tracked (personal settings).
- `pyproject.toml`: description, licence, URLs, `dev` and `docs` dependency groups,
  ruff, pytest and coverage settings.

### Removed
- `ForecastRequest` / `ForecastResponse` from `registry.schemas` and their JSON Schema in
  `scripts/export_schemas.py`: the platform's contract defines the forecast request and
  response for every project.
- Read the Docs hosting (`.readthedocs.yaml`, `mkdocs.dev.yml`) and the `mkdocs-material`
  dependency; the separate docs hooks are one `docs` hook.

### Known issues
- Found in a review of the moved code and not fixed yet (see `docs/dev/design.md`): metrics on
  scaled values (H1), sequence windows across time gaps (H2), whole-series IQR cleaning (H3),
  no best-weight restore in training (H4), scaler setting ignored (H5), Optuna results file not
  readable by `--best-params` (H6), CO2 history not used as input (H7), and 23 medium/low issues
  (incl. M14: consolidate reports success when input files fail to load).

### Development metrics
| PR | Merged | Commits | AI assistant usage |
| --- | --- | --- | --- |
| [#1](https://github.com/multiRH/aq_forecasting/pull/1) `chore/project-scaffolding` | 2026-12-08 | 1 | Claude Code (claude-opus-5-5): 33 requests, 49,753 output / 3,424,067 total tokens |
| [#2](https://github.com/multiRH/aq_forecasting/pull/2) `refactor/port-aq-edge` | 2026-12-08 (via #3) | 7 | Claude Code (claude-opus-5-5): 112 requests, 125,257 output / 28,647,234 total tokens (excludes the review subagent) |
| [#4](https://github.com/multiRH/aq_forecasting/pull/4) `docs/single-pages-site` | 2026-12-10 | 2 | Claude Code (claude-opus-5-5): 22 requests, 19,317 output / 4,623,101 total tokens |
| [#5](https://github.com/multiRH/aq_forecasting/pull/5) `feat/local-mlflow-server` | 2026-12-10 | 2 | Claude Code (claude-opus-5-5): 18 requests, 18,086 output / 2,250,029 total tokens |
| [#6](https://github.com/multiRH/aq_forecasting/pull/6) `chore/readme-badges` | 2026-12-10 | 2 | Claude Code (claude-opus-5-5): 9 requests, 5,563 output / 1,273,916 total tokens |
| [#7](https://github.com/multiRH/aq_forecasting/pull/7) `docs/changelog-dates` | 2026-12-10 | 1 | Claude Code (claude-opus-5-5): 4 requests, 1,708 output / 653,589 total tokens |
| [#8](https://github.com/multiRH/aq_forecasting/pull/8) `feat/codespaces` (Codespaces added, then removed; only the MLflow fix remains) | 2026-12-13 | 6 | Claude Code (claude-opus-5-5; claude-haiku-5-5 for a web-fetch subagent): 72 requests, 53,698 output / 10,434,824 total tokens |
| [#9](https://github.com/multiRH/aq_forecasting/pull/9) `feat/model-registry` | 2026-12-13 | 4 | Claude Code (claude-opus-5-5): 88 requests, 82,965 output / 20,755,834 total tokens |
| [#10](https://github.com/multiRH/aq_forecasting/pull/10) `feat/promote-step` | 2026-12-14 | 2 | Claude Code (claude-opus-5-5): 56 requests, 55,532 output / 15,822,964 total tokens |
| [#11](https://github.com/multiRH/aq_forecasting/pull/11) `chore/mrh-services-sync` (with 2 commits pushed after #10 was merged) | 2026-12-14 | 4 | Claude Code (claude-opus-5-5): 34 requests, 22,026 output / 7,625,430 total tokens |
| [#12](https://github.com/multiRH/aq_forecasting/pull/12) `feat/forecaster-image` | 2026-12-14 | 2 | Claude Code (claude-opus-5-5): 29 requests, 28,092 output / 7,409,547 total tokens |
| [#13](https://github.com/multiRH/aq_forecasting/pull/13) `feat/platform-frame-contract` | 2026-12-14 | 2 | Claude Code (claude-opus-5-5): 51 requests, 41,665 output / 8,109,648 total tokens |
| [#14](https://github.com/multiRH/aq_forecasting/pull/14) `docs/contract-on-request` | 2026-12-14 | 2 | Claude Code (claude-opus-5-5): 4 requests, 2,186 output / 818,048 total tokens |

## [0.1.0] - 2026-12-07

### Added
- Initial `uv` project scaffold (`setup_project.py`).
