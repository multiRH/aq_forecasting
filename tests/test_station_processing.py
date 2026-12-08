import numpy as np
import pandas as pd
import pytest

from aq_forecasting.datautils import station_processing as sp


def test_resample_dataframe_averages_and_drops_duplicates():
    index = pd.to_datetime(
        ["2025-01-01 00:00", "2025-01-01 00:05", "2025-01-01 00:05", "2025-01-01 00:20"]
    )
    df = pd.DataFrame({"CO2": [400.0, 600.0, 999.0, 800.0]}, index=index)
    out = sp.resample_dataframe(df, freq="15min")
    assert out["CO2"].tolist() == [500.0, 800.0]


def test_remove_outliers_clip_and_drop():
    df = pd.DataFrame({"CO2": [300.0, 800.0, 6000.0], "VOC": [10.0, 20.0, 30.0]})
    clipped = sp.remove_outliers(df, method="clip", verbose=False)
    assert clipped["CO2"].tolist() == [400.0, 800.0, 5000.0]
    dropped = sp.remove_outliers(df, method="drop", verbose=False)
    assert dropped["CO2"].tolist() == [800.0]
    with pytest.raises(ValueError):
        sp.remove_outliers(df, method="mean", verbose=False)


def test_analyze_nan_values_counts_per_column():
    df = pd.DataFrame({"a": [1, np.nan, 3], "b": [1, 2, 3]})
    summary = sp.analyze_nan_values(df, show_details=False)
    assert summary.set_index("Column")["NaN_Count"].to_dict() == {"a": 1, "b": 0}


def test_create_complemented_dataframe_fills_gaps_from_second_station():
    index = pd.date_range("2025-01-01", periods=3, freq="15min")
    base = pd.DataFrame({"CO2": [1.0, np.nan, 3.0]}, index=index)
    other = pd.DataFrame({"CO2": [9.0, 2.0, 9.0]}, index=index)
    out = sp.create_complemented_dataframe(base, other, columns=["CO2"])
    assert out["CO2"].tolist() == [1.0, 2.0, 3.0]


@pytest.mark.xfail(strict=True, reason="Known bug M9: fillna(method=...) was removed in pandas 3")
def test_impute_dataframe_runs_on_pandas_3():
    sp.impute_dataframe(pd.DataFrame({"a": [1.0, np.nan, 3.0]}))
