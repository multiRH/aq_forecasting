# Usage

## Command line

```bash
uv run python main.py --help
uv run python main.py                                   # steps from pipeline.steps (prepare, optuna)
uv run python main.py --steps consolidate prepare       # data only
uv run python main.py --steps optuna --station PGB --optuna.n_trials 50
uv run python main.py --steps train --station PGB --logging.level DEBUG
uv run python main.py --steps promote --station PGB --promotion.apply true
uv run python main.py --steps publish --station PGB --publish.target_uri https://mlflow.<domain>
uv run python main.py --config my.yaml --prepare.stations "[PGB, UTEC]"
```

`main.py` lives in the repository root, outside the package, so `src/aq_forecasting` can be
built and published as a library on its own. `--config` (default `configs/config.yaml`)
and `--steps` belong to `main.py`; every
other option is a config override handled by `ConfigHandler`: one option per leaf
key (`--section.key VALUE`, value parsed as YAML), the alias `--station` for
`data.station`, and `--best-params FILE` for Optuna results. Exit code 0 means all
steps finished, 1 that a step failed (see the log in `artifacts/`).

### MLflow tracking server

`optuna` and `train` log through `MLflowHandler`, which reads `MLFLOW_TRACKING_URI`.
`main.py` wraps the steps in `mlflow_tracking()`, which sets that variable for the run
and restores the earlier value afterwards. A value already in the environment is
ignored, so a leftover variable cannot send runs to an old server:

1. `mlflow.enabled` false, or no MLflow step: nothing happens.
2. `mlflow.tracking_uri` set (`--mlflow.tracking_uri URL`): that server is used, e.g. the
   cloud server of `environment_infra`, with `MLFLOW_TRACKING_USERNAME`/`PASSWORD` from
   the environment.
3. Otherwise a server already answering `GET /health` at
   `http://{mlflow.server.host}:{port}` (default `127.0.0.1:5000`) is reused.
4. Otherwise `python -m mlflow server --workers 1 --backend-store-uri
   sqlite:///mlruns/mlflow.db --artifacts-destination mlartifacts --serve-artifacts`
   is started in the background (output in `mlruns/server.log`), polled until healthy
   (`start_timeout`, about 50 s on Windows). At the end the process tree is stopped (`taskkill /T` on Windows, the process
   group elsewhere) unless `mlflow.server.keep_running` is true. A server that does
   not start makes `main.py` exit with code 1 before the first step.

`MLflowHandler` reloads `.env` with `override=True` (known issue M11), so an
`MLFLOW_TRACKING_URI` line in `.env` would still win; `main.py` logs a warning when it
finds one.

Paths are relative to the working directory, like Optuna's and the plots'. Because the
server proxies artifacts (`--serve-artifacts`), clients upload over HTTP, so the same
code works against the local and the cloud server.

### Progress bars

`main.py` shows a `Pipeline` bar over the steps, a per-station bar in `consolidate`
and `prepare`, and Optuna's own bar over the trials. The `train` step has no inner
bar yet (its epoch loop is moved legacy code). Console log lines are routed through
tqdm (`progress_logging`) so they print above the bars; for that, the step modules
and the loggers they create at run time (`STEP_MODULES`, `STEP_RUNTIME_LOGGERS`) are
set up before the bars start. `--logging.progress false` turns the bars off.

## Python

```python
from main import prepare_station  # run from the repository root
from aq_forecasting.utils.config import ConfigHandler
from aq_forecasting.datautils.preprocessing import prepare_data

config = ConfigHandler("configs/config.yaml", argv=[])  # argv=[]: do not read sys.argv
nan_counts, features = prepare_station("UTEC", "data/air/consolidated", "data/air/processed")
prepared = prepare_data(
    features,
    config.get("data.features"),
    config.get("data.target"),
    config.get("preprocessing.train_end_timestamp"),
    config.get("preprocessing.val_end_timestamp"),
)
```

## Notebooks

`notebooks/` holds the exploration notebooks; they import every function from the
package. Start Jupyter from the `notebooks/` folder so the `../data/...` paths
resolve, and clear outputs before committing (outputs can contain station data).

## Development scripts

| Command | Purpose |
| --- | --- |
| `uv run python scripts/token_usage.py [--branch B]` | Claude Code token usage on a branch, as a CHANGELOG line |
| `uv run python scripts/forecaster_image_smoke.py save DIR` / `predict DIR` | Smoke test of the forecaster image: save a model packaged as registered, then load and predict it (inside the image in CI) |
| `uv run python scripts/check_commit_msg.py FILE` | Conventional Commits check (commit-msg hook) |
| `uv run python scripts/add_claude_coauthor.py FILE` | Adds the Claude co-author trailer under Claude Code (prepare-commit-msg hook) |
| `scripts/log_prompt.py` | Claude Code `UserPromptSubmit` hook: appends prompts to `.claude/prompts/` |
| `uv run python scripts/platform_status.py [--days 14]` | Claude Code `SessionStart` hook: fetches a local clone of the platform repo `mrh_services` (`../mrh_services` or `MRH_SERVICES_DIR`) and lists its recent changes to files shared with this repo |
| `python setup_project.py REMOTE_URL` | Bootstraps a new project like this one (already done here) |
