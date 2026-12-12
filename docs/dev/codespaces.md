# Review a PR in GitHub Codespaces

The repository has a dev container (`.devcontainer/`), so any branch or pull request
opens in [GitHub Codespaces](https://github.com/features/codespaces) ready to run:
Python 3.12, uv, all dependency groups, the pre-commit hooks, and the real test data
when you have access to it.

## Open the pull request in a Codespace

- On the PR page: **Code → Codespaces → Create codespace on `<branch>`**, or
- in a terminal: `gh codespace create -R multiRH/aq_forecasting -b <branch>`, then
  `gh codespace code` (VS Code) or `gh codespace ssh`.

At creation, GitHub asks you to authorize read access to the private repository
`multiRH/aq_forecasting-data`: accept it to get the real test data. The first
creation takes a few minutes (`.devcontainer/post-create.sh`: installs uv,
`uv sync --all-groups --locked`, installs the hooks, fetches the data).

## Test data

| Data | Where it comes from | Used by |
| --- | --- | --- |
| Synthetic station frames | `tests/conftest.py`, generated in memory | `pytest` (always, no access needed) |
| Real subset (station `UTEC`) | private repo `multiRH/aq_forecasting-data`, copied to `data/air/consolidated/` | pipeline runs |

The real data never enters this public repository: `data/` is git-ignored.
`.devcontainer/fetch-test-data.sh` copies it at creation and checks again at every
start. `data/` sits in `/workspaces`, which keeps its contents when the Codespace stops
and restarts, until the Codespace is deleted. Without access to the private repository
the script prints a note and the Codespace still works; only the real-data run is
missing.

Maintainers give reviewers access in the data repo's settings (Collaborators, read).
To add or replace data, commit `air/consolidated/{station}.csv` files there
(`;`-separated, columns `Timestamp;ICA;TEM;HUM;CO2;VOC`). The time range must cover
`preprocessing.train_end_timestamp` and `val_end_timestamp` of `configs/config.yaml`.

## Review checklist

```bash
uv run pre-commit run --all-files        # the same checks as CI
uv run pytest                            # tests and coverage
```

A short run of the whole pipeline on the real subset (about 10 minutes on 4 cores;
1 Optuna trial, 2 epochs; the local MLflow server starts by itself):

```bash
uv run python main.py --steps prepare optuna train --station UTEC \
  --prepare.stations "[UTEC]" --optuna.n_trials 1 \
  --optuna.search_space.num_epochs.low 1 --optuna.search_space.num_epochs.high 2 \
  --optuna.search_space.num_epochs.step 1 --training.num_epochs 2 \
  --mlflow.server.keep_running true
```

Then open the forwarded ports (**Ports** tab):

- **5000, MLflow UI**: the runs and models of this run (`mlruns/`, `mlartifacts/`);
- **8000, Docs**: after `uv run mkdocs serve`, the docs of the branch.

Plots are in `plots/`, logs in `artifacts/`. Compare them with `main` by creating a
second Codespace on `main`, or with `git switch main` in the same one.

Delete the Codespace when the review is done (`gh codespace delete`): that also
deletes its copy of the data.
