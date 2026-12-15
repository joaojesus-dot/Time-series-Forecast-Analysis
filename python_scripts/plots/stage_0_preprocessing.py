from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt
import seaborn as sns

from .helpers import _save_figure
from .stage_0_scaling import write_target_scaling_plots


def write_plot_specs(plot_specs: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> None:
    # Stage 0 resolves plot_specs from JSON into frame keys, options and output paths before dispatch.
    handlers = {
        "time_series_groups": _plot_time_series_groups,
        "stacked_time_series": _plot_stacked_time_series,
        "target_granularity_comparison": _plot_target_granularity_comparison,
        "heatmap": _plot_heatmap_from_spec,
        "target_transform_plots": _plot_target_transform_plots,
        "smoothing_std_summary": _plot_smoothing_std_summary,
        "scaling_std_summary": _plot_scaling_std_summary,
    }

    for spec in plot_specs:
        kind = str(spec["kind"])
        if kind == "target_scaling_plots":
            write_target_scaling_plots(spec)
        else:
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

def write_stage0_data_trust_and_aggregation_plots(
    repaired: pd.DataFrame,
    subset_b_datasets: dict[str, pd.DataFrame],
    target_column: str,
    output_dir: Path,
    timestamp_column: str = "date",
    raw_frame: pd.DataFrame | None = None,
    repair_variable: str = "YJJWSLL.AV_0#",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    repaired = repaired.copy()
    if timestamp_column not in repaired.columns:
        return

    repaired[timestamp_column] = pd.to_datetime(repaired[timestamp_column], errors="coerce")
    repaired = repaired.dropna(subset=[timestamp_column]).sort_values(timestamp_column).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 1. Timestamp cadence
    # ------------------------------------------------------------------
    deltas = repaired[timestamp_column].diff().dt.total_seconds().dropna()
    if not deltas.empty:
        counts = deltas.value_counts().sort_index()

        fig, axis = plt.subplots(figsize=(7, 4))
        axis.bar(counts.index.astype(str), counts.values, color="#4c72b0")
        axis.set_title("Timestamp Cadence Check")
        axis.set_xlabel("Seconds between consecutive rows")
        axis.set_ylabel("Count")
        _save_figure(fig, output_dir / "timestamp_cadence.png")

    # ------------------------------------------------------------------
    # 2. Missing-value repair map
    # ------------------------------------------------------------------
    if (
        raw_frame is not None
        and not raw_frame.empty
        and repair_variable in raw_frame.columns
        and repair_variable in repaired.columns
        and timestamp_column in raw_frame.columns
    ):
        raw = raw_frame.copy()
        raw[timestamp_column] = pd.to_datetime(raw[timestamp_column], errors="coerce")
        raw = raw.dropna(subset=[timestamp_column]).sort_values(timestamp_column).reset_index(drop=True)

        missing_mask = raw[repair_variable].isna()
        if missing_mask.any():
            fig, axis = plt.subplots(figsize=(14, 4))
            axis.plot(
                repaired[timestamp_column],
                repaired[repair_variable],
                linewidth=0.9,
                color="#4c72b0",
                label="Repaired series",
            )
            axis.scatter(
                repaired.loc[missing_mask, timestamp_column],
                repaired.loc[missing_mask, repair_variable],
                s=22,
                color="#c44e52",
                label="Repaired missing points",
                zorder=3,
            )
            axis.set_title(f"Missing-Value Repair Map - {repair_variable}")
            axis.set_xlabel("Date")
            axis.set_ylabel(repair_variable)
            axis.legend(loc="best", fontsize=8)
            _save_figure(fig, output_dir / "missing_value_repair_map.png")

    # ------------------------------------------------------------------
    # 3. Aggregation overlay: raw vs 30s vs 1min
    # ------------------------------------------------------------------
    frames_by_granularity: dict[str, pd.DataFrame] = {}
    for key, frame in subset_b_datasets.items():
        key_lower = str(key).lower()
        if key_lower.endswith("_raw") or key_lower == "raw" or key_lower.endswith("raw"):
            frames_by_granularity["raw"] = frame
        elif key_lower.endswith("_30s") or key_lower == "30s" or key_lower.endswith("30s"):
            frames_by_granularity["30s"] = frame
        elif key_lower.endswith("_1min") or key_lower == "1min" or key_lower.endswith("1min"):
            frames_by_granularity["1min"] = frame

    required = {"raw", "30s", "1min"}
    if required.issubset(frames_by_granularity):
        prepared: dict[str, pd.DataFrame] = {}
        for granularity, frame in frames_by_granularity.items():
            if timestamp_column not in frame.columns or target_column not in frame.columns:
                continue
            temp = frame[[timestamp_column, target_column]].dropna().copy()
            temp[timestamp_column] = pd.to_datetime(temp[timestamp_column], errors="coerce")
            temp = temp.dropna(subset=[timestamp_column]).sort_values(timestamp_column)
            prepared[granularity] = temp

        if required.issubset(prepared):
            raw_window = prepared["raw"].head(min(len(prepared["raw"]), 720))
            if not raw_window.empty:
                start_time = raw_window[timestamp_column].min()
                end_time = raw_window[timestamp_column].max()

                fig, axis = plt.subplots(figsize=(14, 5))
                for granularity, linewidth in [("raw", 0.8), ("30s", 1.2), ("1min", 1.6)]:
                    frame = prepared[granularity]
                    frame = frame[
                        (frame[timestamp_column] >= start_time)
                        & (frame[timestamp_column] <= end_time)
                    ]
                    axis.plot(
                        frame[timestamp_column],
                        frame[target_column],
                        linewidth=linewidth,
                        label=granularity,
                    )

                axis.set_title("Target Aggregation Overlay: Raw vs 30s vs 1min")
                axis.set_xlabel("Date")
                axis.set_ylabel(target_column)
                axis.legend(loc="best", fontsize=8)
                _save_figure(fig, output_dir / "aggregation_overlay_raw_30s_1min.png")

    # ------------------------------------------------------------------
    # 4. Rolling mean and rolling std on selected 1min path
    # ------------------------------------------------------------------
    one_min = frames_by_granularity.get("1min")
    if one_min is not None and timestamp_column in one_min.columns and target_column in one_min.columns:
        frame = one_min[[timestamp_column, target_column]].dropna().copy()
        frame[timestamp_column] = pd.to_datetime(frame[timestamp_column], errors="coerce")
        frame = frame.dropna(subset=[timestamp_column]).sort_values(timestamp_column)

        series = pd.to_numeric(frame[target_column], errors="coerce")
        rolling_window = max(5, min(60, len(series) // 10))

        fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

        axes[0].plot(frame[timestamp_column], series, linewidth=0.7, alpha=0.45, label="target")
        axes[0].plot(
            frame[timestamp_column],
            series.rolling(rolling_window).mean(),
            linewidth=1.3,
            label=f"rolling mean ({rolling_window})",
        )
        axes[0].set_title("Rolling Mean - 1min Target")
        axes[0].set_ylabel(target_column)
        axes[0].legend(loc="best", fontsize=8)

        axes[1].plot(
            frame[timestamp_column],
            series.rolling(rolling_window).std(),
            linewidth=1.3,
            color="#c44e52",
            label=f"rolling std ({rolling_window})",
        )
        axes[1].set_title("Rolling Standard Deviation - 1min Target")
        axes[1].set_xlabel("Date")
        axes[1].set_ylabel("Rolling std")
        axes[1].legend(loc="best", fontsize=8)

        _save_figure(fig, output_dir / "rolling_mean_std_1min.png")

def _stage0_pick_dataset(datasets: dict[str, pd.DataFrame], suffix: str) -> pd.DataFrame:
    suffix = str(suffix).lower()
    for key, frame in datasets.items():
        if str(key).lower().endswith(suffix):
            return frame
    for key, frame in datasets.items():
        if suffix in str(key).lower():
            return frame
    return pd.DataFrame()


def _plot_time_series_groups(spec: dict[str, Any], frames: dict[str, pd.DataFrame]) -> None:
    frame = frames[str(spec["frame"])]
    output_dir = Path(spec["output_dir"])
    file_prefix = str(spec["file_prefix"])
    timestamp_column = str(spec.get("timestamp_column", "date"))
    groups = spec["groups"]
    units = spec.get("units", {})

    for group_name, columns in groups.items():
        available_columns = [column for column in columns if column in frame.columns]
        if not available_columns:
            continue

        fig, axis = plt.subplots(figsize=(14, 5))
        for column in available_columns:
            axis.plot(frame[timestamp_column], frame[column], linewidth=1.0, label=column)
        axis.set_title(f"{file_prefix} - {str(group_name).replace('_', ' ').title()}")
        axis.set_xlabel(timestamp_column)
        axis.set_ylabel(units.get(group_name, "Sensor value"))
        axis.legend(loc="upper right", fontsize=8)
        _save_figure(fig, output_dir / f"{file_prefix}_{group_name}.png")


def _plot_stacked_time_series(spec: dict[str, Any], frames: dict[str, pd.DataFrame]) -> None:
    frame = frames[str(spec["frame"])]
    panels = spec["panels"]
    timestamp_column = str(spec.get("timestamp_column", "date"))
    fig, axes = plt.subplots(len(panels), 1, figsize=spec.get("figsize", (14, 7)), sharex=True)
    axes = list(axes) if len(panels) > 1 else [axes]

    for axis, panel in zip(axes, panels):
        axis.plot(
            pd.to_datetime(frame[timestamp_column]),
            frame[panel["column"]],
            color=panel.get("color", "#3366aa"),
            linewidth=panel.get("linewidth", 1),
        )
        axis.set_title(panel["title"])
        axis.set_ylabel(panel["ylabel"])

    axes[-1].set_xlabel(timestamp_column)
    _save_figure(fig, Path(spec["output_path"]))


def _plot_target_granularity_comparison(spec: dict[str, Any], frames: dict[str, pd.DataFrame]) -> None:
    dataset_keys = spec["dataset_keys"]
    target_column = str(spec["target_column"])
    timestamp_column = str(spec.get("timestamp_column", "date"))
    plot_count = len(dataset_keys)
    if plot_count == 0:
        return
    fig, axes = plt.subplots(plot_count, 1, figsize=(14, 3.5 * plot_count), sharey=True)
    axes = list(axes) if plot_count > 1 else [axes]

    for axis, frame_key in zip(axes, dataset_keys):
        frame = frames[frame_key]
        axis.plot(frame[timestamp_column], frame[target_column], linewidth=0.9)
        axis.set_title(frame_key.replace("subset_B_", ""))
        axis.set_xlabel(timestamp_column)
        axis.set_ylabel(spec.get("ylabel", "Target"))

    fig.suptitle(spec["title"])
    _save_figure(fig, Path(spec["output_path"]))


def _plot_heatmap_from_spec(spec: dict[str, Any], frames: dict[str, pd.DataFrame]) -> None:
    frame = frames[str(spec["frame"])]
    sample_step = int(spec.get("sample_step", 1))
    columns = spec.get("columns")

    if sample_step > 1:
        frame = frame.iloc[::sample_step]
    if columns:
        frame = frame[[column for column in columns if column in frame.columns]]
    frame = frame.drop(columns=spec.get("drop_columns", []), errors="ignore")

    fig, axis = plt.subplots(figsize=spec.get("figsize", (12, 10)))
    sns.heatmap(frame.corr(numeric_only=True), cmap="coolwarm", center=0, ax=axis)
    axis.set_title(spec["title"])
    _save_figure(fig, Path(spec["output_path"]))


def _plot_target_transform_plots(spec: dict[str, Any], frames: dict[str, pd.DataFrame]) -> None:
    del frames
    output_dir = Path(spec["output_dir"])
    transform_series = spec["transform_series"]
    by_dataset = {}

    for item in transform_series:
        by_dataset.setdefault(item["id_key"], []).append(item)

    for id_key, records in by_dataset.items():
        original = next(record for record in records if record["transform"] == "original")
        smoothed = [record for record in records if record["transform"] == "trailing_rolling_mean"]
        first_difference = next(record for record in records if record["transform"] == "first_difference")
        second_difference = next(record for record in records if record["transform"] == "second_difference")

        _plot_smoothing_comparison(
            id_key,
            original,
            smoothed,
            output_dir,
            str(spec.get("target_ylabel", "Target")),
            str(spec.get("zoom_duration", "6h")),
        )
        _plot_first_difference(id_key, first_difference, output_dir)
        _plot_difference_comparison(id_key, original, first_difference, second_difference, output_dir)


def _plot_smoothing_std_summary(spec: dict[str, Any], frames: dict[str, pd.DataFrame]) -> None:
    frame = frames[str(spec["frame"])].copy()
    frame["transform_label"] = frame["transform"] + " (" + frame["window"] + ")"
    level_frame = frame[frame["transform"] != "first_difference"]
    differenced_frame = frame[frame["transform"].isin(["first_difference", "second_difference"])]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
    sns.barplot(data=level_frame, x="granularity", y="std", hue="transform_label", ax=axes[0])
    axes[0].set_title("Level Target Std After Aggregation And Smoothing")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Level std")
    axes[0].legend(loc="upper right", fontsize=8)

    sns.barplot(data=differenced_frame, x="granularity", y="std", hue="transform", ax=axes[1])
    axes[1].set_title("Difference Std By Granularity")
    axes[1].set_xlabel("Granularity")
    axes[1].set_ylabel("Delta std")
    axes[1].legend(loc="upper right", fontsize=8)
    _save_figure(fig, Path(spec["output_path"]))


def _plot_scaling_std_summary(spec: dict[str, Any], frames: dict[str, pd.DataFrame]) -> None:
    frame = frames[str(spec["frame"])].copy()
    frame = frame[frame["transform"].isin(["scaled_level", "scaled_first_difference", "scaled_second_difference"])]
    if frame.empty:
        return

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for axis, transform in zip(axes, ["scaled_level", "scaled_first_difference", "scaled_second_difference"]):
        transform_frame = frame[frame["transform"] == transform]
        sns.barplot(data=transform_frame, x="granularity", y="std", hue="scaling_method", ax=axis)
        axis.set_title(transform.replace("_", " ").title())
        axis.set_xlabel("")
        axis.set_ylabel("Std")
        axis.legend(loc="upper right", fontsize=8, title="Scaler")
    axes[-1].set_xlabel("Granularity")
    _save_figure(fig, Path(spec["output_path"]))


def _first_duration_mask(dates: pd.Series, duration: str) -> pd.Series:
    if dates.empty:
        return pd.Series(dtype=bool)
    end_date = dates.min() + pd.Timedelta(duration)
    return dates <= end_date


def _plot_smoothing_comparison(
    id_key: str,
    original: dict[str, Any],
    smoothed: list[dict[str, Any]],
    output_dir: Path,
    ylabel: str,
    zoom_duration: str,
) -> None:
    original_dates = pd.to_datetime(original["dates"]).reset_index(drop=True)
    original_values = pd.Series(original["values"]).reset_index(drop=True)
    smoothed_values = [
        {
            **item,
            "dates": pd.to_datetime(item["dates"]).reset_index(drop=True),
            "values": pd.Series(item["values"]).reset_index(drop=True),
        }
        for item in smoothed
    ]
    zoom_mask = _build_smoothing_zoom_mask(original_dates, original_values, smoothed_values, zoom_duration)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].plot(original_dates[zoom_mask], original_values[zoom_mask], linewidth=0.9, alpha=0.65, label="original")
    for item in smoothed:
        item_values = pd.Series(item["values"]).reset_index(drop=True)
        item_dates = pd.to_datetime(item["dates"]).reset_index(drop=True)
        axes[0].plot(
            item_dates[zoom_mask],
            item_values[zoom_mask],
            linewidth=1.2,
            label=f"rolling mean {item['window']}",
        )
        axes[1].plot(
            item_dates[zoom_mask],
            (original_values - item_values)[zoom_mask],
            linewidth=1.1,
            label=f"original - {item['window']}",
        )

    axes[0].set_title(f"{id_key} - Target Smoothing Zoom")
    axes[0].set_ylabel(ylabel)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set_title("Smoothing Residual")
    axes[1].set_xlabel("date")
    axes[1].set_ylabel("Temp delta")
    if smoothed:
        axes[1].legend(loc="upper right", fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "No smoothing window exceeds this cadence.", ha="center", va="center")
    _save_figure(fig, output_dir / f"{id_key}_target_smoothing_comparison.png")


def _plot_first_difference(id_key: str, first_difference: dict[str, Any], output_dir: Path) -> None:
    dates = pd.to_datetime(first_difference["dates"]).reset_index(drop=True)
    values = pd.Series(first_difference["values"]).reset_index(drop=True)
    clean_values = values.dropna()
    rolling_steps = _steps_for_duration(dates, "1h")
    rolling_abs = values.abs().rolling(window=rolling_steps, min_periods=max(1, rolling_steps // 4)).mean()

    fig, axes = plt.subplots(2, 1, figsize=(14, 7))
    axes[0].hist(clean_values, bins=80, color="#4c72b0", alpha=0.85)
    axes[0].axvline(0, color="#333333", linewidth=0.8)
    axes[0].set_title(f"{id_key} - Target First-Difference Distribution")
    axes[0].set_xlabel("Delta temp")
    axes[0].set_ylabel("Frequency")

    axes[1].plot(dates, rolling_abs, linewidth=1.1, color="#4c72b0")
    axes[1].set_title("Rolling 1h Mean Absolute First Difference")
    axes[1].set_xlabel("date")
    axes[1].set_ylabel("Mean abs delta")
    _save_figure(fig, output_dir / f"{id_key}_target_first_difference.png")


def _plot_difference_comparison(
    id_key: str,
    original: dict[str, Any],
    first_difference: dict[str, Any],
    second_difference: dict[str, Any],
    output_dir: Path,
) -> None:
    original_dates = pd.to_datetime(original["dates"]).reset_index(drop=True)
    original_values = pd.Series(original["values"]).reset_index(drop=True)
    first_values = pd.Series(first_difference["values"]).reset_index(drop=True)
    second_values = pd.Series(second_difference["values"]).reset_index(drop=True)

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    axes[0].plot(original_dates, original_values, linewidth=0.9, color="#1f4b99")
    axes[0].set_title(f"{id_key} - Original Target")
    axes[0].set_ylabel("Target")

    axes[1].plot(original_dates, first_values, linewidth=0.9, color="#4c72b0")
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set_title("First Difference")
    axes[1].set_ylabel("Delta 1")

    axes[2].plot(original_dates, second_values, linewidth=0.9, color="#55a868")
    axes[2].axhline(0, color="#333333", linewidth=0.8)
    axes[2].set_title("Second Difference")
    axes[2].set_xlabel("date")
    axes[2].set_ylabel("Delta 2")
    _save_figure(fig, output_dir / f"{id_key}_target_difference_comparison.png")


def _build_smoothing_zoom_mask(
    dates: pd.Series,
    original_values: pd.Series,
    smoothed_values: list[dict[str, Any]],
    zoom_duration: str,
) -> pd.Series:
    duration = pd.Timedelta(zoom_duration)
    reference = next((item for item in reversed(smoothed_values) if item["values"].notna().any()), None)
    if reference is None or dates.empty:
        return pd.Series([True] * len(dates))

    residual = (original_values - reference["values"]).abs()
    center_position = int(residual.idxmax()) if residual.notna().any() else len(dates) // 2
    center_date = dates.iloc[center_position]
    start_date = max(dates.min(), center_date - duration / 2)
    end_date = start_date + duration
    if end_date > dates.max():
        end_date = dates.max()
        start_date = max(dates.min(), end_date - duration)
    return (dates >= start_date) & (dates <= end_date)


def _steps_for_duration(dates: pd.Series, duration: str) -> int:
    diffs = dates.diff().dropna().dt.total_seconds()
    if diffs.empty:
        return 1
    seconds_per_step = max(float(diffs.median()), 1.0)
    return max(1, round(pd.Timedelta(duration).total_seconds() / seconds_per_step))
