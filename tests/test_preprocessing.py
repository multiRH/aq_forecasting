import numpy as np
import pandas as pd
import pytest

from aq_forecasting.datautils.preprocessing import (
    create_sequences,
    prepare_data,
    scale_data,
    split_data,
)


def test_split_data_uses_inclusive_cutoffs(station_frame):
    train, val, test = split_data(station_frame, "2025-07-02 00:00", "2025-07-03 00:00")
    assert train.index.max() == pd.Timestamp("2025-07-02 00:00")
    assert val.index.min() > train.index.max()
    assert val.index.max() == pd.Timestamp("2025-07-03 00:00")
    assert len(train) + len(val) + len(test) == len(station_frame)


def test_split_data_handles_timezone_aware_index(station_frame):
    df = station_frame.tz_localize("UTC")
    train, _, _ = split_data(df, "2025-07-02 00:00", "2025-07-03 00:00")
    assert train.index.max() == pd.Timestamp("2025-07-02 00:00", tz="UTC")


def test_scale_data_fits_on_train_only(station_frame):
    train, val, test = split_data(station_frame, "2025-07-02 00:00", "2025-07-03 00:00")
    train_s, val_s, _, scaler = scale_data(train, val, test, scaler="standard")
    np.testing.assert_allclose(train_s.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(scaler.mean_, train.mean().to_numpy())
    with pytest.raises(ValueError, match="Unsupported scaler"):
        scale_data(train, val, test, scaler="log")


def test_create_sequences_aligns_inputs_and_targets():
    x = np.arange(10).reshape(-1, 1).astype(float)
    y = np.arange(100, 110).astype(float)
    ts = pd.date_range("2025-01-01", periods=10, freq="15min")
    xs, ys, in_ts, out_ts = create_sequences(
        x, y, ts, input_sequence_length=3, output_sequence_length=2
    )
    assert xs.shape == (6, 3, 1) and ys.shape == (6, 2)
    assert xs[0, :, 0].tolist() == [0, 1, 2]
    assert ys[0].tolist() == [103, 104]
    assert out_ts[0][0] == ts[3]


def test_prepare_data_builds_loaders(station_frame):
    prepared = prepare_data(
        station_frame,
        features=["TEM", "HUM", "VOC"],
        target="CO2",
        train_end_timestamp="2025-07-04 00:00",
        val_end_timestamp="2025-07-05 12:00",
        input_sequence_length=8,
        output_sequence_length=4,
        batch_size=16,
        scaler="minmax",
    )
    xb, yb = next(iter(prepared["train_dataloader"]))
    assert tuple(xb.shape) == (16, 8, 3)
    assert tuple(yb.shape) == (16, 4)
    assert prepared["num_features"] == 3
    assert len(prepared["test_dataset"]) > 0
