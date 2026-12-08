import numpy as np
import pandas as pd
import pytest

from aq_forecasting.datautils.cleaning import (
    fill_short_gaps,
    impute_medium_gaps,
    mask_gaps,
    process_outliers,
)
from aq_forecasting.datautils.features import generate_features


def frame(values, freq="15min"):
    index = pd.date_range("2025-01-01", periods=len(values), freq=freq)
    return pd.DataFrame({"x": values}, index=index, dtype=float)


def test_process_outliers_masks_negative_values_and_iqr_outliers():
    df = frame([10, 11, 12, 11, 10, -1, 12, 500])
    cleaned = process_outliers(df)
    assert cleaned["x"].isna().tolist() == [False] * 5 + [True, False, True]


def test_mask_gaps_selects_runs_by_length():
    nan = np.nan
    df = frame([1, nan, 3, nan, nan, nan, 7, nan, nan, 10])
    short = mask_gaps(df, min_len=0, max_len=2)["x"].tolist()
    medium = mask_gaps(df, min_len=2, max_len=4)["x"].tolist()
    assert short == [False, True, False, False, False, False, False, True, True, False]
    assert medium == [False, False, False, True, True, True, False, False, False, False]


def test_fill_short_gaps_interpolates_inside_only():
    nan = np.nan
    filled = fill_short_gaps(frame([nan, 1, nan, 3, nan, nan, nan, 7]), max_len=2)
    assert np.isnan(filled["x"].iloc[0])  # no extrapolation at the edge
    assert filled["x"].iloc[2] == pytest.approx(2)


def test_impute_medium_gaps_recovers_a_linear_trend():
    values = np.arange(30, dtype=float)
    df = frame(values.copy())
    df.iloc[10:14, 0] = np.nan
    mask = mask_gaps(df, min_len=2, max_len=4)
    filled = impute_medium_gaps(df, mask, window=5)
    np.testing.assert_allclose(filled["x"].to_numpy(), values)


def test_generate_features_uses_only_past_values(station_frame):
    out = generate_features(station_frame, cols=("CO2",), lags=(1, 2), rolling_windows=(4,))
    t = out.index[10]
    position = station_frame.index.get_loc(t)
    assert out.loc[t, "CO2_lag1"] == station_frame["CO2"].iloc[position - 1]
    expected_mean = station_frame["CO2"].iloc[position - 4 : position].mean()
    assert out.loc[t, "CO2_roll_mean4"] == pytest.approx(expected_mean)
    assert not out.isna().any().any()
    assert {"hour_sin1", "hour_cos2", "dow_sin", "is_weekend"} <= set(out.columns)


def test_generate_features_keeps_nans_when_asked(station_frame):
    out = generate_features(station_frame, dropna=False)
    assert len(out) == len(station_frame)
    assert out["CO2_lag24"].isna().sum() == 24
