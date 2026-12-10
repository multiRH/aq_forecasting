# aq_forecasting

[![CI](https://github.com/multiRH/aq_forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/multiRH/aq_forecasting/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://multirh.github.io/aq_forecasting/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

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
  usage, quality gates and the API reference.

## Layout

```text
configs/config.yaml        pipeline settings
main.py                    pipeline CLI (application; imports the package)
src/aq_forecasting/        package: datautils, modelzoo, training, evaluation, utils
notebooks/                 exploration notebooks (import from the package)
tests/                     pytest suite
docs/                      documentation site (GitHub Pages): user/ guide, dev/ pages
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

## Citation

Please cite this software if you use it; see [CITATION.cff](CITATION.cff) or the
**Cite this repository** button on GitHub.

## License and disclaimer

[MIT](LICENSE), copyright the multiRH project. Contributors are listed in
[CONTRIBUTORS.md](CONTRIBUTORS.md), including Claude (AI assistant) for
commits made from Claude Code. This is research software: forecasts are not a
safety system; read the [DISCLAIMER](DISCLAIMER.md).
