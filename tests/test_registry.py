"""Tests for aq_forecasting.registry: the pyfunc forecaster and registered versions.

MLflow runs against a SQLite file in ``tmp_path`` (no server, no network).
"""

from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import pytest
import torch
import yaml
from mlflow import MlflowClient
from sklearn.preprocessing import StandardScaler

from aq_forecasting.registry import versions
from aq_forecasting.registry.forecaster import CO2Forecaster, ForecasterSpec, save_parts
from aq_forecasting.utils.config import ConfigHandler

FEATURES = ["TEM", "HUM", "VOC"]


@pytest.fixture
def spec():
    return ForecasterSpec(
        model_type="BaseLSTM",
        model_kwargs={"hidden_size": 8, "num_layers": 1, "dropout": 0.0},
        features=FEATURES,
        target="CO2",
        input_sequence_length=6,
        output_sequence_length=3,
    )


@pytest.fixture
def parts(spec, station_frame):
    torch.manual_seed(0)
    network = spec.build().eval()
    scaler = StandardScaler().fit(station_frame[[*FEATURES, "CO2"]])
    return network, scaler


@pytest.fixture(scope="module")
def tracking(tmp_path_factory):
    """One SQLite tracking store for this module (creating it takes seconds); artifacts go
    to its folder, which is the working directory. Tests use distinct model names."""
    folder = tmp_path_factory.mktemp("mlflow")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        mlflow.set_tracking_uri(f"sqlite:///{(folder / 'mlflow.db').as_posix()}")
        yield folder
        mlflow.set_tracking_uri(None)


def expected_forecast(spec, network, scaler, window):
    """The forecast computed by hand: scale features, run the network, unscale CO2."""
    scaled = (window[FEATURES].to_numpy() - scaler.mean_[:3]) / scaler.scale_[:3]
    with torch.no_grad():
        out = network(torch.tensor(scaled, dtype=torch.float32).unsqueeze(0)).numpy()[0]
    return out * scaler.scale_[3] + scaler.mean_[3]


def saved_forecaster(tmp_path, spec, network, scaler):
    path = tmp_path / "model"
    artifacts = save_parts(tmp_path / "parts", spec, network, scaler)
    mlflow.pyfunc.save_model(
        path, python_model=CO2Forecaster(), artifacts=artifacts, pip_requirements=[]
    )
    return mlflow.pyfunc.load_model(str(path))


def test_forecaster_predicts_ppm_from_a_window(tmp_path, spec, parts, station_frame):
    network, scaler = parts
    model = saved_forecaster(tmp_path, spec, network, scaler)
    window = station_frame.iloc[-6:]
    forecast = model.predict(window)
    assert list(forecast.columns) == ["h1", "h2", "h3"]
    np.testing.assert_allclose(
        forecast.iloc[0].to_numpy(), expected_forecast(spec, network, scaler, window), rtol=1e-5
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda w: w.iloc[1:], "Expected 6 rows"),
        (lambda w: w.drop(columns="VOC"), "Missing feature columns"),
        (lambda w: w.assign(TEM=np.nan), "missing values"),
    ],
)
def test_forecaster_rejects_bad_windows(tmp_path, spec, parts, station_frame, change, message):
    model = saved_forecaster(tmp_path, spec, *parts)
    with pytest.raises(ValueError, match=message):
        model.predict(change(station_frame.iloc[-6:]))


def test_spec_rejects_unknown_model_type(spec):
    with pytest.raises(ValueError, match="Unsupported model type"):
        ForecasterSpec(**{**spec.__dict__, "model_type": "GRU"}).build()


def test_pip_requirements_are_pinned_without_local_tags():
    pins = versions.pip_requirements()
    torch_pin = next(pin for pin in pins if pin.startswith("torch"))
    assert torch_pin.startswith("torch==") and "+" not in torch_pin


def test_git_commit_reads_the_package_repository_not_the_working_directory(tmp_path):
    package = Path(versions.__file__).parent
    assert len(versions.git_commit(package)) == 40
    assert versions.git_commit(tmp_path) == "unknown"


def test_register_sets_alias_tags_and_moves_the_alias(tracking, spec, parts):
    network, scaler = parts
    with mlflow.start_run():
        first = versions.register_forecaster(
            "aq-co2-TEST", spec, network, scaler, tags={"model_key": "a"}, description="d"
        )
    with mlflow.start_run():
        second = versions.register_forecaster(
            "aq-co2-TEST", spec, network, scaler, tags={"model_key": "b"}
        )
    client = MlflowClient()
    assert (first, second) == ("1", "2")
    assert str(client.get_model_version_by_alias("aq-co2-TEST", "challenger").version) == "2"
    assert client.get_model_version("aq-co2-TEST", "1").description == "d"
    assert versions.find_version("aq-co2-TEST", "a") == "1"
    assert versions.find_version("aq-co2-TEST", "c") is None
    assert versions.find_version("aq-co2-NONE", "a") is None

    loaded = versions.load_network("models:/aq-co2-TEST@challenger")
    for name, value in network.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)


def test_train_registers_a_challenger_with_lineage(tracking, station_frame):
    from aq_forecasting.training import train

    data_path = tracking / "SYN.parquet"
    station_frame.assign(ICA=1).to_parquet(data_path)
    config = {
        "data": {
            "station": "SYN",
            "features": FEATURES,
            "target": "CO2",
            "data_path": str(data_path),
            "drop_columns": ["ICA"],
        },
        "preprocessing": {
            "input_sequence_length": 8,
            "output_sequence_length": 4,
            "train_end_timestamp": "2025-07-04 00:00:00",
            "val_end_timestamp": "2025-07-05 12:00:00",
            "scaler_type": "standard",
        },
        "model": {"type": "BaseLSTM", "hidden_size": 8, "num_layers": 1, "dropout": 0.0},
        "training": {
            "batch_size": 64,
            "num_epochs": 1,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "patience": 2,
            "random_seed": 0,
            "force_retrain": True,
        },
        "device": {"use_cuda": False},
        "visualization": {"save_plots": False, "plot_dir": "plots", "horizons": [1, 4]},
        "mlflow": {
            "enabled": True,
            "registry": {"model_name": "aq-co2-{station}", "alias": "challenger"},
        },
    }
    path = tracking / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    train.main(ConfigHandler(str(path), argv=[]))

    version = MlflowClient().get_model_version_by_alias("aq-co2-SYN", "challenger")
    assert str(version.version) == "1"
    assert version.tags["station"] == "SYN"
    assert version.tags["model_key"].startswith("SYN_BaseLSTM_e1_")
    assert version.tags["train_end_timestamp"] == "2025-07-04 00:00:00"
    assert version.tags["data_start"].startswith("2025-07-01")
    assert len(version.tags["git_commit"]) == 40  # read from the package, not the cwd
    model = mlflow.pyfunc.load_model("models:/aq-co2-SYN@challenger")
    forecast = model.predict(station_frame.iloc[-8:])
    assert forecast.shape == (1, 4)
    assert 0 < forecast.iloc[0, 0] < 2000  # ppm, not scaled units
