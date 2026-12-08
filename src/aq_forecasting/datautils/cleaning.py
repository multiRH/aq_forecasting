"""Cleaning of station time series: outliers and gap imputation.

Moved unchanged from ``data_processing.ipynb`` (section 1.1).
"""

import pandas as pd
from sklearn.linear_model import LinearRegression


def process_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Resample the DataFrame to the specified frequency, identify outliers using IQR,
    and replace negative values with NaN.

    Parameters:
        df (pd.DataFrame): Input DataFrame with a datetime index.

    Returns:
        pd.DataFrame: Processed DataFrame with outliers and negative values replaced by NaN.
    """

    # Calculate IQR-based outliers
    q1 = df.quantile(0.25)
    q3 = df.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    # Replace negative values with NaN
    df_cleaned = df.mask(df < 0)

    # Replace outliers with NaN
    df_cleaned = df_cleaned.mask((df_cleaned < lower_bound) | (df_cleaned > upper_bound))

    return df_cleaned


def mask_gaps(df: pd.DataFrame, min_len: int = 0, max_len: int = None) -> pd.DataFrame:
    """
    Create a mask for gaps (NaN runs) in the DataFrame within the specified range.

    Parameters:
        df (pd.DataFrame): Input DataFrame with a datetime index.
        min_len (int): Minimum length of NaN runs to include in the mask (default: 0).
        max_len (int): Maximum length of NaN runs to include in the mask (default: None).

    Returns:
        pd.DataFrame: Boolean DataFrame where True indicates gaps within the specified range.
    """
    mask = pd.DataFrame(False, index=df.index, columns=df.columns)

    for col in df.columns:
        is_nan = df[col].isna()
        run_id = (is_nan != is_nan.shift()).cumsum()
        run_len = is_nan.groupby(run_id).transform("sum")
        if max_len is not None:
            mask[col] = is_nan & (run_len > min_len) & (run_len <= max_len)
        else:
            mask[col] = is_nan & (run_len > min_len)

    return mask


def fill_short_gaps(df: pd.DataFrame, max_len: int = 2) -> pd.DataFrame:
    """Interpolate runs of at most `max_len` consecutive NaNs."""
    return df.interpolate(method="time", limit=max_len, limit_area="inside")


def impute_medium_gaps(df: pd.DataFrame, mask: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    Impute medium gaps using a linear regression model fitted on valid data within the specified window.

    Parameters:
        df (pd.DataFrame): Input DataFrame with a datetime index.
        mask (pd.DataFrame): Boolean mask indicating medium gaps to be imputed.
        window (int): Number of valid samples to use on each side of the gap.

    Returns:
        pd.DataFrame: DataFrame with medium gaps imputed.
    """
    filled = df.copy()
    hours = pd.Series(
        (df.index - df.index[0]) / pd.Timedelta("1h"),
        index=df.index,
        name="hours",
    )

    for col in df.columns:
        series = df[col]
        for _, gap in series[mask[col]].groupby(mask[col].cumsum()):
            before = series[: gap.index[0]].dropna().iloc[-window:]
            after = series[gap.index[-1]:].dropna().iloc[:window]
            if before.empty or after.empty:
                continue

            train = pd.concat([before, after])
            model = LinearRegression().fit(
                hours.loc[train.index].to_frame(), train
            )
            filled.loc[gap.index, col] = model.predict(
                hours.loc[gap.index].to_frame()
            )
    return filled
