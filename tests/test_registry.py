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
from aq_forecasting.registry.forecaster import build_network
from aq_forecasting.registry.schemas import ForecasterSpec, Measurement, measurements_from_frame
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


def platform_input(window):
    """The input as the platform's generic forecaster builds it (``MODEL_INPUT=frame``):
    ``pd.DataFrame(request.inputs, index=pd.DatetimeIndex(request.times, name="time"))``."""
    inputs = {name: window[name].astype(float).tolist() for name in FEATURES}
    return pd.DataFrame(inputs, index=pd.DatetimeIndex(list(window.index), name="time"))


def expected_forecast(network, scaler, window):
    """The forecast computed by hand: scale features, run the network, unscale CO2."""
    scaled = (window[FEATURES].to_numpy() - scaler.mean_[:3]) / scaler.scale_[:3]
    with torch.no_grad():
        out = network(torch.tensor(scaled, dtype=torch.float32).unsqueeze(0)).numpy()[0]
    return out * scaler.scale_[3] + scaler.mean_[3]


def saved_forecaster(tmp_path, spec, network, scaler):
    path = versions.save_forecaster(tmp_path / "model", spec, network, scaler, requirements=[])
    return mlflow.pyfunc.load_model(str(path))


def test_forecaster_predicts_ppm_for_the_platform_frame(tmp_path, spec, parts, station_frame):
    network, scaler = parts
    model = saved_forecaster(tmp_path, spec, network, scaler)
    window = station_frame.iloc[-6:]
    forecast = model.predict(platform_input(window))

    assert list(forecast.columns) == ["CO2"]
    expected = expected_forecast(network, scaler, window)
    np.testing.assert_allclose(forecast["CO2"], expected, rtol=1e-5)
    last = window.index[-1]
    assert list(forecast.index) == [last + pd.Timedelta(minutes=15 * h) for h in (1, 2, 3)]
    # the platform flattens the output: to_numpy().ravel() gives one value per step
    assert forecast.to_numpy().ravel().tolist() == forecast["CO2"].tolist()


def test_forecaster_signature_and_metadata_describe_the_input(tmp_path, spec, parts):
    metadata = saved_forecaster(tmp_path, spec, *parts).metadata
    assert metadata.signature.inputs.input_names() == FEATURES
    assert metadata.signature.outputs.input_names() == ["CO2"]
    assert metadata.metadata["model_input"] == "frame"
    spec_metadata = metadata.metadata["forecaster_spec"]  # read by the platform's ModelSpec
    assert spec_metadata["features"] == FEATURES and spec_metadata["freq"] == "15min"


def test_forecaster_takes_columns_in_any_order(tmp_path, spec, parts, station_frame):
    model = saved_forecaster(tmp_path, spec, *parts)
    frame = platform_input(station_frame.iloc[-6:])
    pd.testing.assert_frame_equal(model.predict(frame[FEATURES[::-1]]), model.predict(frame))


def drop_first(frame):
    return frame.iloc[1:]


def drop_middle(frame):
    shifted = frame.index.to_series()
    shifted.iloc[0] -= pd.Timedelta(minutes=30)
    return frame.set_axis(pd.DatetimeIndex(shifted, name="time"))


def no_voc(frame):
    return frame.assign(VOC=[*frame["VOC"].iloc[:-1], np.nan])


def humid(frame):
    return frame.assign(HUM=120.0)


def numbered(frame):
    return frame.reset_index(drop=True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (drop_first, "Expected 6 steps"),
        (drop_middle, "15min apart, without gaps"),
        (no_voc, "needs a value for each of"),
        (humid, "less than or equal to 100"),
        (numbered, "DatetimeIndex"),
    ],
)
def test_forecaster_rejects_bad_windows(tmp_path, spec, parts, station_frame, change, message):
    model = saved_forecaster(tmp_path, spec, *parts)
    with pytest.raises(ValueError, match=message):
        model.predict(change(platform_input(station_frame.iloc[-6:])))


def test_forecaster_rejects_a_missing_feature(tmp_path, spec, parts, station_frame):
    model = saved_forecaster(tmp_path, spec, *parts)
    with pytest.raises(mlflow.exceptions.MlflowException, match="VOC"):
        model.predict(platform_input(station_frame.iloc[-6:]).drop(columns="VOC"))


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


def test_spec_validates_its_fields(spec):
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
    forecast = model.predict(platform_input(station_frame.iloc[-8:]))["CO2"]
    assert len(forecast) == 4
    assert all(0 < value < 2000 for value in forecast)  # ppm, not scaled units
    spec = model.metadata.metadata["forecaster_spec"]  # readable by the platform
    assert spec["input_sequence_length"] == 8 and spec["freq"] == "15min"
