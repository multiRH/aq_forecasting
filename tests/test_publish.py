"""Tests for aq_forecasting.registry.publish and the publish step (two SQLite stores)."""

import mlflow
import mlflow.pyfunc
import pytest
import torch
import yaml
from mlflow import MlflowClient
from sklearn.preprocessing import StandardScaler

import main as cli
from aq_forecasting.registry.forecaster import build_network
from aq_forecasting.registry.publish import PublishSettings, publish_version
from aq_forecasting.registry.schemas import ForecasterSpec, measurements_from_frame
from aq_forecasting.registry.versions import register_forecaster

FEATURES = ["TEM", "HUM", "VOC"]


@pytest.fixture
def spec():
    return ForecasterSpec(
        model_type="BaseLSTM",
        model_kwargs={"hidden_size": 4, "num_layers": 1, "dropout": 0.0},
        features=FEATURES,
        target="CO2",
        input_sequence_length=8,
        output_sequence_length=4,
        freq="15min",
    )


def register_local(name, spec, frame):
    """A version on the source (local) store, with lineage and a promotion tag."""
    torch.manual_seed(0)
    scaler = StandardScaler().fit(frame[[*FEATURES, "CO2"]])
    with mlflow.start_run():
        version = register_forecaster(
            name,
            spec,
            build_network(spec).eval(),
            scaler,
            tags={"git_commit": "abc", "promotion_decision": "keep: local only"},
            description="trained locally",
        )
    return version


def target_uri(folder, label):
    return f"sqlite:///{(folder / f'{label}.db').as_posix()}"


def test_publish_copies_the_version_with_lineage(tracking, spec, station_frame):
    name = "aq-co2-PUB"
    source = mlflow.get_tracking_uri()
    register_local(name, spec, station_frame)
    register_local(name, spec, station_frame)  # version 2 is the local challenger
    target = target_uri(tracking, "platform-a")

    result = publish_version(name, source, target, PublishSettings(target_uri=target))

    assert (result.source_version, result.target_version) == ("2", "1")
    assert mlflow.get_tracking_uri() == source  # restored
    client = MlflowClient(tracking_uri=target)
    published = client.get_model_version_by_alias(name, "challenger")
    assert str(published.version) == "1"
    assert published.description == "trained locally"
    assert published.tags["git_commit"] == "abc"
    assert published.tags["source_model_version"] == "2"
    assert published.tags["source_tracking_uri"] == source
    assert "promotion_decision" not in published.tags  # a decision of the source server

    mlflow.set_tracking_uri(target)
    try:
        model = mlflow.pyfunc.load_model(f"models:/{name}@challenger")
    finally:
        mlflow.set_tracking_uri(source)
    assert model.metadata.metadata["forecaster_spec"]["input_sequence_length"] == 8
    request = {"station": "PUB", "measurements": measurements_from_frame(station_frame.iloc[-8:])}
    [response] = model.predict([request])
    assert len(response.co2_ppm) == 4


def test_publish_a_given_version_and_refuse_the_same_server(tracking, spec, station_frame):
    name = "aq-co2-PUB1"
    source = mlflow.get_tracking_uri()
    register_local(name, spec, station_frame)
    target = target_uri(tracking, "platform-b")
    settings = PublishSettings(target_uri=target, version=1, alias="candidate")
    result = publish_version(name, source, target, settings)
    assert result.source_version == "1" and result.alias == "candidate"
    assert str(MlflowClient(target).get_model_version_by_alias(name, "candidate").version) == "1"
    with pytest.raises(ValueError, match="same server"):
        publish_version(name, source, source + "/", settings)


def test_publish_step_runs_from_main(tracking, spec, station_frame):
    name = "aq-co2-PUBSTEP"
    source = mlflow.get_tracking_uri()
    register_local(name, spec, station_frame)
    target = target_uri(tracking, "platform-c")
    config_path = tracking / "publish.yaml"
    config = {
        "data": {"station": "PUBSTEP"},
        "logging": {"level": "INFO", "name": "test", "progress": False},
        "mlflow": {
            "enabled": True,
            "tracking_uri": source,  # the "local" store; no server is started
            "registry": {"model_name": "aq-co2-{station}"},
        },
        "publish": {"target_uri": target, "version": None, "alias": "challenger"},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert cli.main(["--config", str(config_path), "--steps", "publish"]) == 0
    assert (
        MlflowClient(target)
        .get_model_version_by_alias(name, "challenger")
        .tags["source_model_version"]
        == "1"
    )

    config["publish"]["target_uri"] = None
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert cli.main(["--config", str(config_path), "--steps", "publish"]) == 1  # no target
