from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

from matplotlib import axes
import matplotlib.pyplot as plt
from networkx import density
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from .helpers import *  # noqa: F403

# Stage 0 preprocessing and target-profiling plots.

def write_plot_specs(plot_specs: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> None:
    handlers = {
        "time_series_groups": _plot_time_series_groups,
        "stacked_time_series": _plot_stacked_time_series,
        "target_granularity_comparison": _plot_target_granularity_comparison,
        "heatmap": _plot_heatmap_from_spec,
        "target_transform_plots": _plot_target_transform_plots,
        "smoothing_std_summary": _plot_smoothing_std_summary,
        "scaling_std_summary": _plot_scaling_std_summary,
        "target_scaling_plots": _plot_target_scaling_plots,
    }

    for spec in plot_specs:
        kind = str(spec["kind"])
        handlers[kind](spec, frames)

def write_target_profiling_plots(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    output_dir: Path,
    timestamp_column: str = "date",
    max_lags: int = 120,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    comparable_frames: list[pd.DataFrame] = []
    for id_key, dataset in datasets.items():
        if target_column not in dataset.columns or timestamp_column not in dataset.columns:
            continue
        frame = dataset[[timestamp_column, target_column]].dropna().copy()
        if frame.empty:
            continue
        frame[timestamp_column] = pd.to_datetime(frame[timestamp_column], errors="coerce")
        frame["granularity"] = str(id_key).replace("subset_B_", "")
        comparable_frames.append(frame)

    if comparable_frames:
        compact = pd.concat(comparable_frames, ignore_index=True)

        fig, axes = plt.subplots(2, 2, figsize=(16, 9))
        axes = axes.ravel()

        raw_like = comparable_frames[0].sort_values(timestamp_column)
        axes[0].plot(raw_like[timestamp_column], raw_like[target_column], linewidth=0.8, color="#1f4b99")
        axes[0].set_title("Target overview")
        axes[0].set_xlabel(timestamp_column)
        axes[0].set_ylabel(target_column)

        zoom_end = min(len(raw_like), max(120, len(raw_like) // 12))
        zoom = raw_like.head(zoom_end)
        axes[1].plot(zoom[timestamp_column], zoom[target_column], linewidth=1.0, color="#55a868")
        axes[1].set_title("Target zoom")
        axes[1].set_xlabel(timestamp_column)
        axes[1].set_ylabel(target_column)

        values = pd.to_numeric(raw_like[target_column], errors="coerce").dropna()
        axes[2].hist(values, bins=60, alpha=0.85, color="#4c72b0")
        axes[2].axvline(values.mean(), linestyle="--", linewidth=1.0, color="#222222", label="mean")
        axes[2].axvline(values.mean() - values.std(), linestyle=":", linewidth=1.0, color="#555555", label="±1 std")
        axes[2].axvline(values.mean() + values.std(), linestyle=":", linewidth=1.0, color="#555555")
        axes[2].set_title("Target distribution")
        axes[2].set_xlabel(target_column)
        axes[2].set_ylabel("Frequency")
        axes[2].legend(fontsize=8)

        std_frame = (
            compact.groupby("granularity", as_index=False)[target_column]
            .std()
            .rename(columns={target_column: "std"})
        )
        sns.barplot(data=std_frame, x="granularity", y="std", ax=axes[3], color="#4c72b0")
        axes[3].set_title("Target standard deviation by granularity")
        axes[3].set_xlabel("Granularity")
        axes[3].set_ylabel("Std. deviation")

        fig.suptitle("Stage 0 - Target profile summary", fontsize=14)
        _save_figure(fig, output_dir / "stage0_target_profile_summary.png")

        acf_count = min(len(comparable_frames), 3)
        fig, axes = plt.subplots(acf_count, 1, figsize=(12, 3.6 * acf_count))
        axes = list(axes) if acf_count > 1 else [axes]

        for axis, frame in zip(axes, comparable_frames[:acf_count]):
            series = pd.to_numeric(frame[target_column], errors="coerce").dropna()
            granularity = str(frame["granularity"].iloc[0])
            if len(series) < 20:
                continue
            plot_acf(series, lags=min(max_lags, len(series) - 2), ax=axis, title=f"ACF - {granularity}")

        _save_figure(fig, output_dir / "stage0_acf_comparison_by_granularity.png")

    for id_key, dataset in datasets.items():
        series = dataset[target_column].dropna().reset_index(drop=True)
        if len(series) < 20:
            continue

        dates = pd.to_datetime(dataset[timestamp_column], errors="coerce").reset_index(drop=True)
        valid = dates.notna()
        series = series[valid].reset_index(drop=True)
        dates = dates[valid].reset_index(drop=True)

        if len(series) < 20:
            continue

        rolling_window = max(5, min(120, len(series) // 20))
        rolling_mean = series.rolling(rolling_window).mean()
        rolling_std = series.rolling(rolling_window).std()

        fig, axes = plt.subplots(2, 2, figsize=(15, 9))
        axes = axes.ravel()

        axes[0].plot(dates, series, linewidth=0.8)
        axes[0].set_title(f"{id_key} - Target")
        axes[0].set_xlabel(timestamp_column)
        axes[0].set_ylabel(target_column)

        axes[1].plot(dates, series, linewidth=0.5, alpha=0.35, label="target")
        axes[1].plot(dates, rolling_mean, linewidth=1.1, label=f"rolling mean ({rolling_window})")
        axes[1].plot(dates, rolling_std, linewidth=1.1, label=f"rolling std ({rolling_window})")
        axes[1].set_title("Rolling Mean And Std")
        axes[1].set_xlabel(timestamp_column)
        axes[1].legend(loc="upper right", fontsize=8)

        plot_acf(series, lags=min(max_lags, len(series) - 2), ax=axes[2], title="Autocorrelation")
        plot_pacf(
            series,
            lags=min(max_lags, len(series) // 2 - 1, 60),
            ax=axes[3],
            title="Partial Autocorrelation",
            method="ywm",
        )

        _save_figure(fig, output_dir / f"{id_key}_target_profile.png")
        
def write_target_correlation_barplots(
    correlation_summary: pd.DataFrame,
    output_dir: Path,
    top_n: int = 8,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if correlation_summary.empty:
        return

    for granularity, frame in correlation_summary.groupby("granularity"):
        top_frame = frame.sort_values("abs_correlation", ascending=False).head(top_n)
        fig, axis = plt.subplots(figsize=(12, 5))
        sns.barplot(data=top_frame, x="variable", y="correlation", ax=axis, color="#1f4b99")
        axis.set_title(f"{granularity} - Top Target Correlations")
        axis.set_xlabel("Variable")
        axis.set_ylabel("Correlation With Target")
        axis.tick_params(axis="x", rotation=60)
        _save_figure(fig, output_dir / f"{granularity}_target_correlation_barplot.png")

    main_granularity = (
        "1min"
        if "1min" in set(correlation_summary["granularity"].astype(str))
        else str(correlation_summary["granularity"].iloc[0])
    )

    top_variables = (
        correlation_summary[correlation_summary["granularity"].astype(str).eq(main_granularity)]
        .sort_values("abs_correlation", ascending=False)
        .head(top_n)["variable"]
        .tolist()
    )

    if not top_variables:
        return

    stability = correlation_summary[correlation_summary["variable"].isin(top_variables)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    top_main = stability[stability["granularity"].astype(str).eq(main_granularity)].sort_values(
        "abs_correlation",
        ascending=False,
    )
    sns.barplot(data=top_main, x="variable", y="correlation", ax=axes[0], color="#1f4b99")
    axes[0].set_title(f"Top target correlations - {main_granularity}")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Correlation")
    axes[0].tick_params(axis="x", rotation=65)

    pivot = stability.pivot_table(index="variable", columns="granularity", values="correlation", aggfunc="first")
    pivot = pivot.loc[[variable for variable in top_variables if variable in pivot.index]]
    pivot.plot(kind="bar", ax=axes[1])
    axes[1].set_title("Correlation stability across granularities")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Correlation")
    axes[1].tick_params(axis="x", rotation=65)
    axes[1].legend(loc="best", fontsize=8, title="Granularity")

    _save_figure(fig, output_dir / "stage0_multivariate_readiness.png")

def _stage0_pick_dataset(datasets: dict[str, pd.DataFrame], suffix: str) -> pd.DataFrame:
    suffix = str(suffix).lower()
    for key, frame in datasets.items():
        if str(key).lower().endswith(suffix):
            return frame
    for key, frame in datasets.items():
        if suffix in str(key).lower():
            return frame
    return pd.DataFrame()

