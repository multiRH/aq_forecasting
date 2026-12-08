# aq_forecasting developer docs

`aq_forecasting` is a Python package for multi-step CO2 forecasting from indoor
air-quality station data (CO2, temperature, humidity, VOC), with an LSTM model
per station and a Streamlit interface planned on top.

!!! note "Status"
    The previous implementation (`aq_edge`, notebooks and scripts) has been moved
    into the package without behaviour changes, behind one CLI. Its known issues
    are listed in [Design](design.md#known-issues-and-improvements) and are fixed
    in follow-up changes.

| Page | Contents |
| --- | --- |
| [Architecture](architecture.md) | Layers, steps, data rules |
| [Design](design.md) | Diagrams, module origins, known issues |
| [Set-up](setup.md) | Development environment and hooks |
| [Usage](usage.md) | Command line and Python API |
| [Quality gates](quality.md) | Pre-commit, CI, docs publishing, PR checklist |
| [API reference](api.md) | Generated from the docstrings |

End users: see the [user guide](https://multirh.github.io/aq_forecasting/).
