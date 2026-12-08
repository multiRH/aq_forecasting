"""Exploratory plots of the cleaned station data (15-min grid).

Moved unchanged from ``data_processing.ipynb`` (sections 1.1 and 2.1).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.seasonal import STL

sns.set_theme(style="whitegrid")


def plot_dataframes(dataframes: list[pd.DataFrame], station: str, column: str = 'CO2', labels: list[str] = None) -> None:
    """
    Plot multiple DataFrames for a specific station and column with different line styles and colors.

    Parameters:
        dataframes (list[pd.DataFrame]): List of DataFrames to plot.
        station (str): Name of the station.
        column (str): Column to plot (default: 'CO2').
        labels (list[str]): List of labels for the DataFrames (default: None).
    """
    plt.figure(figsize=(12, 6))
    if labels is None:
        labels = [f'DataFrame {i+1}' for i in range(len(dataframes))]

    line_styles = ['-', '--', '-.', ':']
    colors = ['blue', 'orange', 'green', 'red']

    for i, (df, label) in enumerate(zip(dataframes, labels)):
        plt.plot(df.index, df[column], label=label, linestyle=line_styles[i % len(line_styles)], color=colors[i % len(colors)], alpha=0.7)

    plt.title(f"Station: {station}")
    plt.xlabel("Timestamp")
    plt.ylabel("Values")
    plt.ylim(0)  # Set y-axis limits for better visibility
    plt.legend()
    plt.grid()
    plt.show()


# 1. Distributions -----------------------------------------------------------
def plot_distributions(clean: pd.DataFrame) -> None:
    """Histograms and boxplots per column, and skewness."""
    n = len(clean.columns)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6))
    for i, col in enumerate(clean.columns):
        sns.histplot(clean[col], bins=50, ax=axes[0, i])
        sns.boxplot(y=clean[col], ax=axes[1, i])
    fig.tight_layout()
    print("Skewness:\n", clean.skew().round(2))


# 2. Temporal patterns -------------------------------------------------------
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

def plot_temporal_patterns(clean: pd.DataFrame, col: str) -> None:
    """Hourly profile with quantile band, weekday profile, heatmap."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    by_hour = clean[col].groupby(clean.index.hour)
    median = by_hour.median()
    axes[0].plot(median.index, median, label="median")
    axes[0].fill_between(median.index, by_hour.quantile(0.1),
                         by_hour.quantile(0.9), alpha=0.3, label="10-90 %")
    axes[0].set(title=f"{col} by hour", xlabel="hour")
    axes[0].legend()

    by_day = clean[col].groupby(clean.index.dayofweek).mean()
    by_day.index = [DAYS[i] for i in by_day.index]
    by_day.plot.bar(ax=axes[1], rot=0)
    axes[1].set(title=f"{col} by weekday")

    pivot = (clean[col]
             .groupby([clean.index.dayofweek, clean.index.hour])
             .mean().unstack())
    pivot.index = [DAYS[i] for i in pivot.index]
    sns.heatmap(pivot, cmap="viridis", ax=axes[2])
    axes[2].set(title=f"{col}: weekday x hour", xlabel="hour",
                ylabel="")
    axes[2].tick_params(axis="y", rotation=0)
    fig.tight_layout()


# 3. Correlations -----------------------------------------------------------
def plot_correlations(clean: pd.DataFrame) -> None:
    """Spearman correlation (raw) + pairplot."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(clean.corr(method="spearman"), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Spearman")
    fig.tight_layout()

    sns.pairplot(clean.sample(min(len(clean), 3000), random_state=0),
                 corner=True, plot_kws={"s": 6, "alpha": 0.4})
    plt.show()

def plot_correlations_features(
    clean: pd.DataFrame,
    method: str = "spearman",
    annot: bool | None = None,        # None = auto (on if <= 25 variables)
    cluster: bool = False,            # reorder variables so correlated ones sit together
    pairplot_cols: list | None = None,  # subset for the pairplot; None = skip it
    sample_size: int = 3000,
) -> None:
    """Correlation heatmap (lower triangle) + optional pairplot of selected variables."""
    corr = clean.corr(method=method)
    n = len(corr)

    # Optional: hierarchical ordering so correlated groups form visible blocks
    if cluster:
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import squareform
        dist = 1 - corr.abs().to_numpy()
        np.fill_diagonal(dist, 0)
        order = leaves_list(linkage(squareform(dist, checks=False), "average"))
        corr = corr.iloc[order, order]

    if annot is None:
        annot = n <= 25

    # Size scales with the number of variables
    side = max(7, 0.55 * n + 2)
    fig, ax = plt.subplots(figsize=(side, side * 0.85))

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # hide the redundant upper triangle
    sns.heatmap(
        corr, mask=mask, ax=ax,
        annot=annot, fmt=".2f", annot_kws={"size": max(5, 11 - n // 3)},
        cmap="coolwarm", center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.4, linecolor="white",
        cbar_kws={"shrink": 0.7, "label": method.capitalize()},
    )
    ax.set_title(f"{method.capitalize()} correlation")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()

    # Pairplot only for a chosen subset (20x20 panels is unreadable)
    if pairplot_cols:
        sample = clean[pairplot_cols].sample(min(len(clean), sample_size), random_state=0)
        sns.pairplot(sample, corner=True, plot_kws={"s": 6, "alpha": 0.4})

    plt.show()
