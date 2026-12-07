import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def station_frame():
    """Synthetic 15-min station data with a daily CO2 cycle (no real data)."""
    index = pd.date_range("2025-07-01", periods=4 * 24 * 6, freq="15min", name="Timestamp")
    hours = np.arange(len(index)) / 4
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "TEM": 22 + np.sin(2 * np.pi * hours / 24) + rng.normal(0, 0.1, len(index)),
            "HUM": 45 + 5 * np.cos(2 * np.pi * hours / 24) + rng.normal(0, 0.5, len(index)),
            "VOC": 100 + 10 * np.sin(2 * np.pi * hours / 12) + rng.normal(0, 1, len(index)),
            "CO2": 600 + 200 * np.sin(2 * np.pi * hours / 24) ** 2 + rng.normal(0, 5, len(index)),
        },
        index=index,
    )
