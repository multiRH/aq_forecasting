# Usage

## Command line

```bash
uv run python main.py --help
uv run python main.py                                   # steps from pipeline.steps (prepare, optuna)
uv run python main.py --steps consolidate prepare       # data only
uv run python main.py --steps optuna --station PGB --optuna.n_trials 50
uv run python main.py --steps train --station PGB --logging.level DEBUG
uv run python main.py --config my.yaml --prepare.stations "[PGB, UTEC]"
```

`main.py` lives in the repository root, outside the package, so `src/aq_forecasting` can be
built and published as a library on its own. `--config` (default `configs/config.yaml`)
and `--steps` belong to `main.py`; every
other option is a config override handled by `ConfigHandler`: one option per leaf
key (`--section.key VALUE`, value parsed as YAML), the alias `--station` for
`data.station`, and `--best-params FILE` for Optuna results. Exit code 0 means all
steps finished, 1 that a step failed (see the log in `artifacts/`).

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
| `uv run python scripts/check_commit_msg.py FILE` | Conventional Commits check (commit-msg hook) |
| `uv run python scripts/add_claude_coauthor.py FILE` | Adds the Claude co-author trailer under Claude Code (prepare-commit-msg hook) |
| `scripts/log_prompt.py` | Claude Code `UserPromptSubmit` hook: appends prompts to `.claude/prompts/` |
| `python setup_project.py REMOTE_URL` | Bootstraps a new project like this one (already done here) |
