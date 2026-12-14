"""Publish one model version from the local MLflow server to the platform's server.

Experiments (Optuna trials, training runs with plots and data copies) stay on the local
server. Only the chosen version is copied: the registered model folder (weights, scaler,
``ForecasterSpec``, package code, signature; about 1 MB). On the target it becomes a new
version of the same registered model, with the alias ``challenger``, its lineage tags and
``source_*`` tags pointing back to the local version and run. Promotion then happens on
the target (``promote`` with ``--mlflow.tracking_uri <target>``).
"""

import tempfile
from datetime import UTC, datetime

import mlflow
import mlflow.artifacts
from mlflow import MlflowClient
from mlflow.entities import RunStatus
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, Field

from aq_forecasting.registry.versions import MODEL_ARTIFACT

# Tags that describe a decision on one server; they are not copied to another.
SERVER_TAG_PREFIXES = ("promot",)


class PublishSettings(BaseModel):
    """Settings of the ``publish`` config section."""

    target_uri: str | None = Field(
        default=None, description="Tracking URI of the platform's MLflow server"
    )
    version: int | None = Field(
        default=None, description="Local version to publish; None = alias challenger"
    )
    alias: str = Field(default="challenger", description="Alias set on the published version")


class Published(BaseModel):
    """Result of a publication."""

    model_name: str
    source_uri: str
    source_version: str
    target_uri: str
    target_version: str
    alias: str


def experiment_id(client: MlflowClient, name: str) -> str:
    """Id of the experiment ``name`` on the client's server, created if missing."""
    experiment = client.get_experiment_by_name(name)
    return experiment.experiment_id if experiment else client.create_experiment(name)


def publish_version(
    name: str, source_uri: str, target_uri: str, settings: PublishSettings
) -> Published:
    """Copy one version of ``name`` from ``source_uri`` to ``target_uri``.

    Args:
        name: Registered model name, e.g. ``aq-co2-UTEC``.
        source_uri: Tracking URI of the local server.
        target_uri: Tracking URI of the platform's server (credentials from
            ``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD``).
        settings: Which version, and the alias to set on the target.

    Returns:
        The source and target versions.

    Raises:
        ValueError: Source and target are the same server.
    """
    if source_uri.rstrip("/") == target_uri.rstrip("/"):
        raise ValueError(f"Source and target are the same server: {source_uri}")
    source = MlflowClient(tracking_uri=source_uri)
    if settings.version is not None:
        version = source.get_model_version(name, str(settings.version))
    else:
        version = source.get_model_version_by_alias(name, "challenger")

    tags = {
        key: value for key, value in version.tags.items() if not key.startswith(SERVER_TAG_PREFIXES)
    }
    tags.update(
        {
            "source_tracking_uri": source_uri,
            "source_model_version": str(version.version),
            "source_run_id": version.run_id or "unknown",
            "published_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )

    with tempfile.TemporaryDirectory() as tmp:
        folder = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{name}/{version.version}",
            tracking_uri=source_uri,
            dst_path=tmp,
        )
        # An explicit client, not the fluent API: no global tracking URI or active
        # experiment is changed, so the caller's local runs are unaffected.
        target = MlflowClient(tracking_uri=target_uri)
        run = target.create_run(
            experiment_id(target, f"publish_{name}"),
            run_name=f"{name}-v{version.version}",
            tags=tags,
        )
        try:
            target.log_artifacts(run.info.run_id, folder, artifact_path=MODEL_ARTIFACT)
        except Exception:  # boundary: mark the run failed, then re-raise
            target.set_terminated(run.info.run_id, RunStatus.to_string(RunStatus.FAILED))
            raise
        target.set_terminated(run.info.run_id)

    try:
        target.create_registered_model(name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    published = target.create_model_version(
        name,
        source=f"{run.info.artifact_uri}/{MODEL_ARTIFACT}",
        run_id=run.info.run_id,
        tags=tags,
        description=version.description,
    )
    target.set_registered_model_alias(name, settings.alias, published.version)
    return Published(
        model_name=name,
        source_uri=source_uri,
        source_version=str(version.version),
        target_uri=target_uri,
        target_version=str(published.version),
        alias=settings.alias,
    )
