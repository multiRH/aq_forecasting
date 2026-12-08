# Set-up

Requirements: [uv](https://docs.astral.sh/uv/) and git. uv installs Python 3.12
(pinned in `.python-version`).

```bash
git clone git@github.com:multiRH/aq_forecasting.git
cd aq_forecasting
uv sync --all-groups        # runtime + dev (pytest, ruff, pre-commit) + docs (mkdocs)
uv run pre-commit install   # pre-commit, commit-msg and prepare-commit-msg hooks
```

| Dependency group | Contents | Install |
| --- | --- | --- |
| runtime | pandas, matplotlib, plotly, streamlit, ... | `uv sync` |
| `dev` | pytest, pytest-cov, ruff, pre-commit, pyyaml | default with `uv sync` |
| `docs` | mkdocs, mkdocs-material (user guide), mkdocstrings | `uv sync --group docs` |

Add dependencies with `uv add <package>` (runtime) or `uv add --group dev <package>`;
both update `pyproject.toml` and `uv.lock`. Commit the lock file.

Secrets (for example MLflow credentials) go in a git-ignored `.env` file.
