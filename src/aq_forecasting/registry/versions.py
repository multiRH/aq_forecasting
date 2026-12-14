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
import torch
from mlflow import MlflowClient

import aq_forecasting
from aq_forecasting.registry.forecaster import (
    MODEL_INPUT,
    CO2Forecaster,
    model_signature,
    save_parts,
)
from aq_forecasting.registry.schemas import ForecasterSpec

MODEL_ARTIFACT = "forecaster"
SERVING_PACKAGES = ("torch", "numpy", "pandas", "pydantic", "scikit-learn", "mlflow")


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


def forecaster_model(
    folder: Path, spec: ForecasterSpec, network: torch.nn.Module, scaler, requirements=None
) -> dict:
    """Arguments of ``mlflow.pyfunc.log_model`` / ``save_model`` for one forecaster.

    The single definition of what a registered model contains: the parts written to
    ``folder`` (weights, scaler, spec), the package code (``code_paths``, so serving needs
    no aq_forecasting install), pinned requirements, the signature (one column per
    feature) and, as metadata, the spec and the input convention (``model_input``).

    Args:
        folder: Folder for the parts; it must exist until the model is logged or saved.
        spec: Architecture and data settings of ``network``.
        network: The trained network.
        scaler: The scaler fitted on the training split (``features + [target]``).
        requirements: Pip requirements; ``None`` = :func:`pip_requirements`.
    """
    return {
        "python_model": CO2Forecaster(),
        "artifacts": save_parts(Path(folder), spec, network, scaler),
        "code_paths": [str(Path(aq_forecasting.__file__).parent)],
        "pip_requirements": pip_requirements() if requirements is None else requirements,
        "signature": model_signature(spec),
        # Readable without loading the model: mlflow.models.get_model_info(uri).metadata
        "metadata": {"forecaster_spec": spec.model_dump(mode="json"), "model_input": MODEL_INPUT},
    }


def save_forecaster(
    path: Path | str, spec: ForecasterSpec, network: torch.nn.Module, scaler, requirements=None
) -> Path:
    """Save the forecaster as an MLflow model folder, packaged exactly as registered."""
    with tempfile.TemporaryDirectory() as tmp:
        mlflow.pyfunc.save_model(
            str(path), **forecaster_model(Path(tmp), spec, network, scaler, requirements)
        )
    return Path(path)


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
            name=MODEL_ARTIFACT, **forecaster_model(Path(tmp), spec, network, scaler)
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
