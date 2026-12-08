# aq_forecasting

[![CI](https://github.com/multiRH/aq_forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/multiRH/aq_forecasting/actions/workflows/ci.yml)
[![User guide](https://img.shields.io/badge/docs-user%20guide-blue)](https://multirh.github.io/aq_forecasting/)
[![Developer docs](https://img.shields.io/badge/docs-Read%20the%20Docs-teal)](https://aq-forecasting.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Multi-step CO2 forecasting for indoor air-quality monitoring stations. From the
readings of a station (CO2, temperature, humidity, VOC), an LSTM model per
station forecasts the next CO2 values, so a room can be ventilated before the
air gets stale.

> **Status: in development.** This repository is a fresh scaffold; the
> forecasting pipeline is being ported from the previous implementation. The
> package currently installs and runs a placeholder command.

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
uv run aq-forecasting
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
