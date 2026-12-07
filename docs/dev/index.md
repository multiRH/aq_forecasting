# aq_forecasting developer docs

`aq_forecasting` is a Python package for multi-step CO2 forecasting from indoor
air-quality station data (CO2, temperature, humidity, VOC), with an LSTM model
per station and a Streamlit interface planned on top.

!!! note "Status"
    The repository is a fresh scaffold. The previous implementation (`aq_edge`)
    is kept locally, outside version control, and is being ported module by
    module. [Architecture](architecture.md) describes both the legacy pipeline
    and the target design.

| Page | Contents |
| --- | --- |
| [Architecture](architecture.md) | Pipeline, modules, invariants, outputs |
| [Set-up](setup.md) | Development environment and hooks |
| [Usage](usage.md) | Command line and Python API |
| [Quality gates](quality.md) | Pre-commit, CI, docs publishing, PR checklist |
| [API reference](api.md) | Generated from the docstrings |

End users: see the [user guide](https://multirh.github.io/aq_forecasting/).
