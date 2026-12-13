"""Tests for aq_forecasting.registry: the pyfunc forecaster and registered versions.

MLflow runs against a SQLite file in ``tmp_path`` (no server, no network).
"""

from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from mlflow import MlflowClient
from pydantic import ValidationError
from sklearn.preprocessing import StandardScaler

from aq_forecasting.registry import versions
from aq_forecasting.registry.forecaster import CO2Forecaster, build_network, save_parts
from aq_forecasting.registry.schemas import (
    ForecasterSpec,
    ForecastRequest,
    ForecastResponse,
    Measurement,
    measurements_from_frame,
)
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
        freq="15min",
    )


@pytest.fixture
def parts(spec, station_frame):
    torch.manual_seed(0)
    network = build_network(spec).eval()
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


def request_for(window, station="SYN"):
    """A ForecastRequest as a consumer sends it (plain dicts) from a frame of rows."""
    measurements = [m.model_dump() for m in measurements_from_frame(window)]
    return {"station": station, "measurements": measurements}


def expected_forecast(network, scaler, window):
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


def test_forecaster_predicts_ppm_for_each_request(tmp_path, spec, parts, station_frame):
    network, scaler = parts
    model = saved_forecaster(tmp_path, spec, network, scaler)
    first, second = station_frame.iloc[-6:], station_frame.iloc[-12:-6]
    responses = model.predict([request_for(first), request_for(second, station=None)])

    assert all(isinstance(response, ForecastResponse) for response in responses)
    assert responses[0].horizons == [1, 2, 3]
    np.testing.assert_allclose(
        responses[0].co2_ppm, expected_forecast(network, scaler, first), rtol=1e-5
    )
    np.testing.assert_allclose(
        responses[1].co2_ppm, expected_forecast(network, scaler, second), rtol=1e-5
    )
    last = first.index[-1]
    assert responses[0].timestamps == [
        (last + pd.Timedelta(minutes=15 * h)).to_pydatetime() for h in (1, 2, 3)
    ]
    assert responses[0].station == "SYN" and responses[1].station is None


def test_forecaster_signature_comes_from_the_pydantic_models(tmp_path, spec, parts):
    signature = saved_forecaster(tmp_path, spec, *parts).metadata.signature
    assert "measurements: Array({CO2: double (optional)" in str(signature.inputs)
    assert "co2_ppm: Array(double)" in str(signature.outputs)


def drop_first(request):
    request["measurements"].pop(0)


def drop_middle(request):
    request["measurements"].pop(3)
    request["measurements"].insert(0, {**request["measurements"][0]})
    request["measurements"][0]["timestamp"] -= pd.Timedelta(minutes=30)


def no_voc(request):
    request["measurements"][2]["VOC"] = None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (drop_first, "Expected 6 measurements"),
        (drop_middle, "15min apart, without gaps"),
        (no_voc, "needs a value for each of"),
    ],
)
def test_forecaster_rejects_bad_windows(tmp_path, spec, parts, station_frame, change, message):
    model = saved_forecaster(tmp_path, spec, *parts)
    request = request_for(station_frame.iloc[-6:])
    change(request)
    with pytest.raises(ValueError, match=message):
        model.predict([request])


def test_forecaster_rejects_requests_that_do_not_match_the_schema(tmp_path, spec, parts):
    model = saved_forecaster(tmp_path, spec, *parts)
    with pytest.raises(mlflow.exceptions.MlflowException, match="type hint"):
        model.predict([{"measurements": [{"timestamp": "2025-07-01T00:00:00Z", "TEM": "warm"}]}])


def test_measurement_schema_matches_the_station_data(station_frame):
    frame = station_frame.assign(ICA=2).iloc[:2]
    frame.iloc[0, frame.columns.get_loc("VOC")] = np.nan
    first, second = measurements_from_frame(frame)
    assert first.VOC is None and second.ICA == 2
    assert first.timestamp == frame.index[0]
    with pytest.raises(ValidationError):
        Measurement(timestamp=first.timestamp, HUM=120)  # % must be 0-100
    with pytest.raises(ValidationError):
        Measurement(timestamp=first.timestamp, PM25=3.0)  # unknown field


def test_request_and_spec_validate_their_fields(spec, station_frame):
    newer, older = measurements_from_frame(station_frame.iloc[:2])[::-1]
    with pytest.raises(ValidationError, match="increasing time order"):
        ForecastRequest(measurements=[newer, older])
    with pytest.raises(ValidationError):
        ForecastRequest(measurements=[older], unknown=1)
    with pytest.raises(ValidationError, match="Measurement fields"):
        ForecasterSpec(**{**spec.model_dump(), "features": ["TEM", "PM25"]})
    with pytest.raises(ValidationError):
        ForecasterSpec(**{**spec.model_dump(), "model_type": "GRU"})
    with pytest.raises(ValidationError):
        ForecasterSpec(**{**spec.model_dump(), "input_sequence_length": 0})
    with pytest.raises(ValidationError):
        ForecasterSpec(**{**spec.model_dump(), "freq": "every now and then"})
    assert spec.step().total_seconds() == 900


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
        "prepare": {"freq": "15min"},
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
    [forecast] = model.predict([request_for(station_frame.iloc[-8:])])
    assert forecast.horizons == [1, 2, 3, 4]
    assert all(0 < value < 2000 for value in forecast.co2_ppm)  # ppm, not scaled units
    assert len(forecast.timestamps) == 4
    spec = model.metadata.metadata["forecaster_spec"]  # readable by the platform
    assert spec["input_sequence_length"] == 8 and spec["freq"] == "15min"
