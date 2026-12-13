# aq_forecasting

[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![REUSE status](https://api.reuse.software/badge/github.com/multiRH/aq_forecasting)](https://api.reuse.software/info/github.com/multiRH/aq_forecasting)
[![Project status: WIP](https://www.repostatus.org/badges/latest/wip.svg)](https://www.repostatus.org/#wip)
[![CI](https://github.com/multiRH/aq_forecasting/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/multiRH/aq_forecasting/actions/workflows/ci.yml)
[![Docs](https://github.com/multiRH/aq_forecasting/actions/workflows/pages.yml/badge.svg?branch=main)](https://multirh.github.io/aq_forecasting/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](.pre-commit-config.yaml)
[![Conventional Commits](https://img.shields.io/badge/Conventional%20Commits-1.0.0-fe5196?logo=conventionalcommits&logoColor=white)](https://conventionalcommits.org)
[![Citation](https://img.shields.io/badge/cite-CITATION.cff-blue)](CITATION.cff)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/multiRH/aq_forecasting)

Multi-step CO2 forecasting for indoor air-quality monitoring stations. From the
readings of a station (CO2, temperature, humidity, VOC), an LSTM model per
station forecasts the next CO2 values, so a room can be ventilated before the
air gets stale.

> **Status: in development.** The previous implementation (`aq_edge`) has been
> moved into this package unchanged, behind one command. A review found issues
> that affect the forecast quality; they are listed in the
> [design doc](https://multirh.github.io/aq_forecasting/dev/design/#known-issues-and-improvements)
> and fixed in follow-up changes.

## User guide (no programming needed)

The [full user guide](https://multirh.github.io/aq_forecasting/) explains every
step with commands you can copy and paste. In short:

1. **Install uv**, a small program that installs Python for you
   ([how](https://multirh.github.io/aq_forecasting/user/setup/)):
   Windows PowerShell `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`,
   macOS/Linux `curl -LsSf https://astral.sh/uv/install.sh | sh`.
2. **Download** this project (green **Code** button → **Download ZIP**), unzip it,
   open a terminal in the folder and run `uv sync` (a few minutes the first time).
3. **Add your data**: one file per station in `data/air/consolidated/`, e.g.
   `UTEC.csv`, with the columns `Timestamp;TEM;HUM;VOC;CO2`. Raw station exports go
   to `data/air/raw/` instead (then also run step `consolidate`).
4. **Run** ([what each step does](https://multirh.github.io/aq_forecasting/user/use/)):

   ```bash
   uv run python main.py --steps prepare optuna train --station UTEC
   ```

   Progress bars show the steps; plots of forecast against measurement land in
   `plots/`, and a log file in `artifacts/` explains any error. Runs and trained
   models are recorded by a local MLflow server that starts by itself
   (`mlruns/`, `mlartifacts/`).

The results are experimental (see the
[disclaimer](https://multirh.github.io/aq_forecasting/user/disclaimer/)). Unsure
about a term? See the [glossary](https://multirh.github.io/aq_forecasting/user/glossary/).

## Documentation

One site on GitHub Pages, <https://multirh.github.io/aq_forecasting/>:

- **User guide**: install and use the tool, glossary, citation, disclaimer.
- **Developers**: architecture, design (with diagrams and the known issues), set-up,
  usage, quality gates, the API reference and reviewing a PR in Codespaces.

## Layout

```text
configs/config.yaml        pipeline settings
main.py                    pipeline CLI (application; imports the package)
src/aq_forecasting/        package: datautils, modelzoo, training, evaluation, utils
notebooks/                 exploration notebooks (import from the package)
tests/                     pytest suite
docs/                      documentation site (GitHub Pages): user/ guide, dev/ pages
.devcontainer/             GitHub Codespaces set-up (fetches the private test data)
.claude/prompts/           every prompt given to Claude Code, versioned
```

## Development

```bash
uv sync --all-groups               # runtime, dev and docs dependencies
uv run pre-commit install          # local hooks, identical to CI
uv run pre-commit run --all-files  # lint, format, tests, docs build
uv run pytest                      # tests only
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and the pull-request
checklist, and [CHANGELOG.md](CHANGELOG.md) for changes and development metrics
(including AI token usage per PR).

**Review a pull request in GitHub Codespaces**: on the PR, *Code → Codespaces → Create
codespace*. Everything is installed, and with the Codespaces secret `AQ_TEST_DATA` a small
real test subset is in `data/` too; the data is in no git repository
([guide](https://multirh.github.io/aq_forecasting/dev/codespaces/)).

## Citation

Please cite this software if you use it; see [CITATION.cff](CITATION.cff) or the
**Cite this repository** button on GitHub.

## License and disclaimer

[MIT](LICENSE), copyright the multiRH project. Contributors are listed in
[CONTRIBUTORS.md](CONTRIBUTORS.md), including Claude (AI assistant) for
commits made from Claude Code. This is research software: forecasts are not a
safety system; read the [DISCLAIMER](DISCLAIMER.md).
