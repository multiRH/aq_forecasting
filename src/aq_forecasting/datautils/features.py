"""Feature generation: calendar harmonics, lags and past-only rolling statistics.

Moved unchanged from ``data_processing.ipynb`` (section 3).
"""

import numpy as np
import pandas as pd


def generate_features(
    df: pd.DataFrame,
    cols=("TEM", "HUM", "VOC", "CO2"),
    lags=(1, 2, 3, 6, 12, 24),
    rolling_windows=(6, 24),
    rolling_stats=("mean", "std"),        # any of: mean, std, min, max
    harmonics=(1, 2),                     # number of sin/cos pairs for hour of day
    weekend_flag: bool = True,
    dropna: bool = True,
) -> pd.DataFrame:

    df = df.sort_index().copy()           # index is already a DatetimeIndex named "Timestamp"
    idx = df.index

    # --- Temporal features ---
    hour_frac = (idx.hour * 3600 + idx.minute * 60 + idx.second) / 86400  # 0..1
    dow_frac = (idx.dayofweek + hour_frac) / 7                            # 0..1, Monday = 0

    feats = {}
    for k in harmonics:
        feats[f"hour_sin{k}"] = np.sin(2 * np.pi * k * hour_frac)
        feats[f"hour_cos{k}"] = np.cos(2 * np.pi * k * hour_frac)

    feats["dow_sin"] = np.sin(2 * np.pi * dow_frac)
    feats["dow_cos"] = np.cos(2 * np.pi * dow_frac)

    if weekend_flag:
        feats["is_weekend"] = (idx.dayofweek >= 5).astype(int)

    # --- Lag and rolling features for each variable ---
    for col in cols:
        # Lags: single past values
        for lag in lags:
            feats[f"{col}_lag{lag}"] = df[col].shift(lag)

        # Rolling: statistics over the previous w rows (shift(1) excludes the current value)
        past = df[col].shift(1)
        for w in rolling_windows:
            roll = past.rolling(w)
            for stat in rolling_stats:
                feats[f"{col}_roll_{stat}{w}"] = getattr(roll, stat)()

    out = pd.concat([df, pd.DataFrame(feats, index=idx)], axis=1)

    if dropna:
        out = out.dropna()   # removes the first max(max(lags), max(rolling_windows)) + 1 rows

    return out
