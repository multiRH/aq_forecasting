"""Register station forecasters under one stable name per station, with aliases and lineage.

One registered model per station (``mlflow.registry.model_name``, default
``aq-co2-{station}``); every training run adds a version. A new version gets the alias
``mlflow.registry.alias`` (default ``challenger``); promotion moves the alias ``champion``
to the version that is served, so consumers load ``models:/aq-co2-<station>@champion``
and never need a redeploy. Stages ("Production", …) are deprecated in MLflow and not used.
"""

from __future__ import annotations

import subprocess
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd
import torch
from mlflow import MlflowClient
from mlflow.models import infer_signature

import aq_forecasting
from aq_forecasting.registry.forecaster import CO2Forecaster, ForecasterSpec, save_parts

MODEL_ARTIFACT = "forecaster"
SERVING_PACKAGES = ("torch", "numpy", "pandas", "scikit-learn", "mlflow")


def git_commit(cwd: Path | str | None = None) -> str:
    """Return the git commit checked out in ``cwd``, or ``"unknown"`` outside a repository.

    Pass the package folder rather than the working directory: runs usually start from
    another folder (a scratch directory, a container's working directory).
    """
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def pip_requirements() -> list[str]:
    """Pinned requirements of the serving environment (local tags like ``+cpu`` dropped)."""
    pins = []
    for package in SERVING_PACKAGES:
        try:
            pins.append(f"{package}=={version(package).split('+')[0]}")
        except PackageNotFoundError:
            pins.append(package)
    return pins


def model_signature(spec: ForecasterSpec):
    """Signature of :class:`CO2Forecaster`: feature columns in, ``h1`` … ``hN`` out."""
    window = pd.DataFrame(0.0, index=range(spec.input_sequence_length), columns=spec.features)
    forecast = pd.DataFrame([[0.0] * spec.output_sequence_length], columns=spec.output_columns)
    return infer_signature(window, forecast)


def register_forecaster(
    name: str,
    spec: ForecasterSpec,
    network: torch.nn.Module,
    scaler,
    *,
    alias: str | None = "challenger",
    tags: dict[str, str] | None = None,
    description: str | None = None,
) -> str:
    """Log the forecaster to the active run, register it as a new version and set the alias.

    Args:
        name: Registered model name, e.g. ``aq-co2-UTEC``.
        spec: Architecture and data settings of ``network``.
        network: The trained network.
        scaler: The scaler fitted on the training split (``features + [target]``).
        alias: Alias moved to the new version; ``None`` or empty sets none.
        tags: Lineage tags of the version (strings).
        description: Version description.

    Returns:
        The new version number, as a string.
    """
    with tempfile.TemporaryDirectory() as tmp:
        info = mlflow.pyfunc.log_model(
            name=MODEL_ARTIFACT,
            python_model=CO2Forecaster(),
            artifacts=save_parts(Path(tmp), spec, network, scaler),
            code_paths=[str(Path(aq_forecasting.__file__).parent)],
            pip_requirements=pip_requirements(),
            signature=model_signature(spec),
        )
    model_version = mlflow.register_model(info.model_uri, name, tags=tags or {})
    client = MlflowClient()
    if description:
        client.update_model_version(name, model_version.version, description=description)
    if alias:
        client.set_registered_model_alias(name, alias, model_version.version)
    return str(model_version.version)


def find_version(name: str, model_key: str) -> str | None:
    """Return the newest version of ``name`` tagged with ``model_key``, or ``None``."""
    client = MlflowClient()
    try:
        versions = client.search_model_versions(f"name = '{name}'")
    except mlflow.exceptions.MlflowException:
        return None
    matching = [v for v in versions if v.tags.get("model_key") == model_key]
    if not matching:
        return None
    return str(max(int(v.version) for v in matching))


def load_network(model_uri: str) -> torch.nn.Module:
    """Load the PyTorch network inside a registered forecaster, e.g. ``models:/n/3``."""
    return mlflow.pyfunc.load_model(model_uri).unwrap_python_model().network
