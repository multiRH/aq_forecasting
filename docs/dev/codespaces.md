# Review a PR in GitHub Codespaces

The repository has a dev container (`.devcontainer/`), so any branch or pull request
opens in [GitHub Codespaces](https://github.com/features/codespaces) ready to run:
Python 3.12, uv, all dependency groups, the pre-commit hooks, and the real test data
when the secret `AQ_TEST_DATA` is set.

## Open the pull request in a Codespace

- On the PR page: **Code → Codespaces → Create codespace on `<branch>`**, or
- in a terminal: `gh codespace create -R multiRH/aq_forecasting -b <branch>`, then
  `gh codespace code` (VS Code) or `gh codespace ssh`.

At creation, GitHub asks for the secret `AQ_TEST_DATA` if your account has not set it
(see below); you can skip it, the Codespace still works. The first creation takes a few
minutes (`.devcontainer/post-create.sh`: installs uv, `uv sync --all-groups --locked`,
installs the hooks, restores the data).

## Test data

| Data | Where it comes from | Used by |
| --- | --- | --- |
| Synthetic station frames | `tests/conftest.py`, generated in memory | `pytest` (always, nothing needed) |
| Real subset: station `UTEC`, 2025-07-05 to 2025-08-10 (4,833 rows) | Codespaces secret `AQ_TEST_DATA`, unpacked to `data/air/consolidated/` | pipeline runs |

The real data is in **no** git repository: not in this public one, and not in a separate
data repository. It is stored as a GitHub Codespaces secret, encrypted by GitHub and
exported only into the Codespaces it is granted to. `.devcontainer/restore-test-data.sh`
unpacks it with `scripts/codespace_data.py` at creation and checks again at every start.
`data/` (git-ignored) sits in `/workspaces`, which keeps its contents when the Codespace
stops and restarts, until the Codespace is deleted; the secret itself persists in your
account for every new Codespace. Without the secret the script prints a note and only the
real-data run is missing.

A secret holds at most 48 KB, so it holds a short time window: xz-compressed, as a tar,
base64-encoded. The window must cover `preprocessing.train_end_timestamp` and
`val_end_timestamp` of `configs/config.yaml` (train, validation and test rows).

**Set the secret** (once per reviewer; a maintainer passes on the station file). It is a
secret of your account, granted to this repository only:

```bash
uv run python scripts/codespace_data.py pack data/air/consolidated/UTEC.csv \
  --start 2025-07-05 --end 2025-08-10 \
  | gh secret set AQ_TEST_DATA --user --app codespaces --repos multiRH/aq_forecasting
```

or paste the printed value at *GitHub → Settings → Codespaces → Secrets → New secret*
(name `AQ_TEST_DATA`, repository `multiRH/aq_forecasting`). `pack` refuses a value that
is too large: shorten the window. A running Codespace sees a new secret after a restart.

## Review checklist

```bash
uv run pre-commit run --all-files        # the same checks as CI
uv run pytest                            # tests and coverage
```

A short run of the whole pipeline on the real subset (about 10 minutes on 4 cores,
measured on the full UTEC file;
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
