# aq_forecasting

[![CI](https://github.com/multiRH/aq_forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/multiRH/aq_forecasting/actions/workflows/ci.yml)
[![User guide](https://img.shields.io/badge/docs-user%20guide-blue)](https://multirh.github.io/aq_forecasting/)
[![Developer docs](https://img.shields.io/badge/docs-Read%20the%20Docs-teal)](https://aq-forecasting.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Multi-step CO2 forecasting for indoor air-quality monitoring stations. From the
readings of a station (CO2, temperature, humidity, VOC), an LSTM model per
station forecasts the next CO2 values, so a room can be ventilated before the
air gets stale.

> **Status: in development.** The previous implementation (`aq_edge`) has been
> moved into this package unchanged, behind one command. A review found issues
> that affect the forecast quality; they are listed in the
> [design doc](https://aq-forecasting.readthedocs.io/en/latest/design/#known-issues-and-improvements)
> and fixed in follow-up changes.

## Documentation

- **[User guide](https://multirh.github.io/aq_forecasting/)**: install and use
  the tool, no programming needed (GitHub Pages).
- **[Developer docs](https://aq-forecasting.readthedocs.io/)**: architecture,
  set-up, usage and API reference (Read the Docs).

## Quick start

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12).

```bash
git clone https://github.com/multiRH/aq_forecasting.git
cd aq_forecasting
uv sync
uv run python main.py --help
uv run python main.py --steps prepare optuna --station UTEC   # data in data/air/consolidated
```

Steps: `consolidate` (merge raw exports), `prepare` (clean, fill gaps, features),
`optuna` (hyperparameter search), `train` (train and test). Settings live in
[`configs/config.yaml`](configs/config.yaml); any of them can be overridden, e.g.
`--optuna.n_trials 20`. Station data stays outside git (`data/` is ignored).

## Layout

```text
configs/config.yaml        pipeline settings
main.py                    pipeline CLI (application; imports the package)
src/aq_forecasting/        package: datautils, modelzoo, training, evaluation, utils
notebooks/                 exploration notebooks (import from the package)
tests/                     pytest suite
docs/user, docs/dev        user guide (GitHub Pages), developer docs (Read the Docs)
.claude/prompts/           every prompt given to Claude Code, versioned
```

## Development

```bash
uv sync --all-groups               # runtime, dev and docs dependencies
uv run pre-commit install          # local hooks, identical to CI
uv run pre-commit run --all-files  # lint, format, tests, docs builds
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
