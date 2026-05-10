from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import numpy as np

sns.set_theme(style="whitegrid")

# Shared plotting utilities used by stage/model-specific plot modules.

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

def _plot_target_scaling_plots(spec: dict[str, Any], frames: dict[str, pd.DataFrame]) -> None:
    del frames

    output_dir = Path(spec["output_dir"])
    scaling_series = spec["scaling_series"]
    by_dataset: dict[str, list[dict[str, Any]]] = {}

    for item in scaling_series:
        by_dataset.setdefault(item["id_key"], []).append(item)

    for id_key, records in by_dataset.items():
        level_records = [record for record in records if record["transform"] == "scaled_level"]
        first_records = [record for record in records if record["transform"] == "scaled_first_difference"]

        if not level_records:
            continue

        level_by_method = {
            str(record["scaling_method"]).lower(): record
            for record in level_records
        }
        first_by_method = {
            str(record["scaling_method"]).lower(): record
            for record in first_records
        }

        minmax_level = (
            level_by_method.get("minmax")
            or level_by_method.get("min-max")
            or level_by_method.get("min_max")
        )
        standard_level = (
            level_by_method.get("standard")
            or level_by_method.get("zscore")
            or level_by_method.get("z-score")
        )
        minmax_first = (
            first_by_method.get("minmax")
            or first_by_method.get("min-max")
            or first_by_method.get("min_max")
        )
        standard_first = (
            first_by_method.get("standard")
            or first_by_method.get("zscore")
            or first_by_method.get("z-score")
        )

        if minmax_level is None or standard_level is None:
            continue

        fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
        axes = axes.ravel()

        # ------------------------------------------------------------------
        # Panel 1 - min-max test/zoom behavior against the nominal upper bound.
        # ------------------------------------------------------------------
        minmax_dates = pd.to_datetime(minmax_level["dates"]).reset_index(drop=True)
        minmax_values = pd.Series(minmax_level["values"]).reset_index(drop=True)
        minmax_mask = _first_duration_mask(minmax_dates, str(spec.get("zoom_duration", "6h")))

        axes[0].plot(
            minmax_dates[minmax_mask],
            minmax_values[minmax_mask],
            linewidth=1.0,
            color="#4c72b0",
            label="min-max scaled target",
        )
        axes[0].axhline(
            1.0,
            color="#c44e52",
            linestyle="--",
            linewidth=1.2,
            label="train-fitted upper bound = 1.0",
        )
        axes[0].set_title("Min-max scaling can exceed the train range")
        axes[0].set_xlabel("date")
        axes[0].set_ylabel("Min-max scaled target")
        axes[0].legend(fontsize=8)

        # ------------------------------------------------------------------
        # Panel 2 - z-score behavior on the same style of zoom.
        # ------------------------------------------------------------------
        standard_dates = pd.to_datetime(standard_level["dates"]).reset_index(drop=True)
        standard_values = pd.Series(standard_level["values"]).reset_index(drop=True)
        standard_mask = _first_duration_mask(standard_dates, str(spec.get("zoom_duration", "6h")))

        axes[1].plot(
            standard_dates[standard_mask],
            standard_values[standard_mask],
            linewidth=1.0,
            color="#dd8452",
            label="z-score scaled target",
        )
        axes[1].axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, label="train mean")
        axes[1].axhline(1.0, color="#777777", linestyle=":", linewidth=0.9, label="+1 train std")
        axes[1].axhline(-1.0, color="#777777", linestyle=":", linewidth=0.9, label="-1 train std")
        axes[1].set_title("Z-score has no hard [0, 1] saturation range")
        axes[1].set_xlabel("date")
        axes[1].set_ylabel("Z-score scaled target")
        axes[1].legend(fontsize=8)

        # ------------------------------------------------------------------
        # Panel 3 - first-difference distributions.
        # ------------------------------------------------------------------
        if minmax_first is not None and standard_first is not None:
            minmax_d1 = pd.Series(minmax_first["values"]).dropna()
            standard_d1 = pd.Series(standard_first["values"]).dropna()

            axes[2].hist(
                minmax_d1,
                bins=80,
                alpha=0.65,
                color="#4c72b0",
                label=f"min-max std={minmax_d1.std():.3f}",
            )
            axes[2].hist(
                standard_d1,
                bins=80,
                alpha=0.45,
                color="#dd8452",
                label=f"z-score std={standard_d1.std():.3f}",
            )
            axes[2].set_title("First-difference signal: min-max is more compressed")
            axes[2].set_xlabel("Scaled first difference")
            axes[2].set_ylabel("Frequency")
            axes[2].legend(fontsize=8)

            # --------------------------------------------------------------
            # Panel 4 - decision bar chart.
            # --------------------------------------------------------------
            decision = pd.DataFrame(
                {
                    "scaler": ["min-max", "z-score"],
                    "first_difference_std": [minmax_d1.std(), standard_d1.std()],
                }
            )
            sns.barplot(
                data=decision,
                x="scaler",
                y="first_difference_std",
                ax=axes[3],
                color="#4c72b0",
            )
            axes[3].set_title("Learning-signal strength after differencing")
            axes[3].set_xlabel("Scaler")
            axes[3].set_ylabel("Std. dev. of scaled first difference")

            ratio = standard_d1.std() / minmax_d1.std() if minmax_d1.std() != 0 else np.nan
            if np.isfinite(ratio):
                axes[3].text(
                    0.5,
                    max(decision["first_difference_std"]) * 0.92,
                    f"z-score keeps ≈{ratio:.1f}x more variation",
                    ha="center",
                    fontsize=10,
                )
        else:
            axes[2].set_visible(False)
            axes[3].set_visible(False)

        fig.suptitle(f"{id_key} - Scaling decision: z-score vs min-max", fontsize=13)
        _save_figure(fig, output_dir / f"{id_key}_scaling_decision.png")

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

def _downsample_by_step(frame: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if len(frame.index) <= max_points:
        return frame
    stride = max(1, len(frame.index) // max_points)
    sampled = frame.iloc[::stride].copy()
    if sampled.iloc[-1]["step"] != frame.iloc[-1]["step"]:
        sampled = pd.concat([sampled, frame.tail(1)], ignore_index=True)
    return sampled

def _safe_filename(value: str) -> str:
    return (
        value.replace("/", "-")
        .replace("\\", "-")
        .replace(":", "-")
        .replace(" ", "_")
        .replace("=", "_")
    )

def dataframe_to_markdown_like(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "_No rows available._"
    available = [column for column in columns if column in frame.columns]
    if not available:
        return "_No matching columns available._"
    lines = ["| " + " | ".join(available) + " |", "| " + " | ".join(["---"] * len(available)) + " |"]
    for row in frame[available].to_dict("records"):
        lines.append("| " + " | ".join(_format_markdown_value(row[column]) for column in available) + " |")
    return "\n".join(lines)

def _format_markdown_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)

def _load_stage_mlp_metrics(stage_dir: Path, stage_label: str) -> pd.DataFrame:
    path = stage_dir / "tables" / "forecasting_summary" / "univariate_mlp_test_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing MLP metrics table: {path}")
    frame = pd.read_csv(path)
    frame = frame[frame.get("split", "test") == "test"].copy()
    for column in ["mae", "rmse", "r2", "learning_rate_init", "training_seconds"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["stage"] = stage_label
    return frame

def _load_stage_mlp_forecasts(stage_dir: Path, stage_label: str) -> pd.DataFrame:
    candidates = [
        stage_dir / "forecasting" / "mlp_forecasts.csv",
        stage_dir / "forecasting" / "univariate" / "mlp_forecasts.csv",
    ]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        print(f"[stage3-comparison] No mlp_forecasts.csv found for {stage_label}: {stage_dir}", flush=True)
        return pd.DataFrame()
    frame = pd.read_csv(path)
    required = {"ds", "y", "forecast", "granularity", "candidate_label", "model_variant", "learning_rate_init"}
    if not required.issubset(frame.columns):
        print(f"[stage3-comparison] Forecast file is missing required columns: {path}", flush=True)
        return pd.DataFrame()
    frame["ds"] = pd.to_datetime(frame["ds"], errors="coerce")
    frame["stage"] = stage_label
    for column in ["y", "forecast", "learning_rate_init"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "split" in frame.columns:
        frame = frame[frame["split"] == "test"].copy()
    return frame.dropna(subset=["ds", "y", "forecast"])

def _write_stage3_metric_comparison(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "stage3_all_mlp_metrics.csv", index=False)
    best_stage3 = _best_archived_rows(
        metrics[metrics["comparison_family"] == "Advanced MLP"].copy(),
        ["granularity", "candidate_label"],
        "r2",
    )
    baseline = metrics[metrics["comparison_family"] == "Baseline"].copy()
    summary = baseline.merge(
        best_stage3,
        on=["granularity", "candidate_label"],
        suffixes=("_baseline", "_stage3_best"),
    )
    if summary.empty:
        return
    summary["r2_delta"] = summary["r2_stage3_best"] - summary["r2_baseline"]
    summary["mae_delta"] = summary["mae_stage3_best"] - summary["mae_baseline"]
    summary["rmse_delta"] = summary["rmse_stage3_best"] - summary["rmse_baseline"]
    summary["mae_change_pct"] = 100.0 * summary["mae_delta"] / summary["mae_baseline"]
    summary["rmse_change_pct"] = 100.0 * summary["rmse_delta"] / summary["rmse_baseline"]
    summary.to_csv(output_dir / "stage3_best_vs_baseline_summary.csv", index=False)

    clustered = pd.concat([baseline, metrics[metrics["comparison_family"] == "Advanced MLP"]], ignore_index=True)
    clustered["plot_model"] = clustered.apply(_stage3_metric_plot_label, axis=1)
    for metric in ["r2", "mae", "rmse"]:
        fig, axis = plt.subplots(figsize=(12, 5))
        sns.barplot(data=clustered, x="granularity", y=metric, hue="plot_model", ax=axis)
        axis.set_title(f"Stage 3 Advanced MLP vs Stage 2 Baseline - {metric.upper()}")
        axis.set_xlabel("Granularity")
        axis.set_ylabel(metric.upper())
        axis.legend(loc="best", fontsize=8, title="Model")
        _save_figure(fig, output_dir / f"stage3_vs_baseline_{metric}.png")

    delta_long = summary.melt(
        id_vars=["granularity", "candidate_label", "model_variant_stage3_best"],
        value_vars=["r2_delta", "mae_delta", "rmse_delta"],
        var_name="metric_delta",
        value_name="delta",
    )
    fig, axis = plt.subplots(figsize=(12, 5))
    sns.barplot(data=delta_long, x="granularity", y="delta", hue="metric_delta", ax=axis)
    axis.axhline(0.0, color="#333333", linewidth=0.9)
    axis.set_title("Best Stage 3 MLP Change Relative To Stage 2 Baseline")
    axis.set_xlabel("Granularity")
    axis.set_ylabel("Stage 3 best - baseline")
    axis.legend(loc="best", fontsize=8, title="Metric delta")
    _save_figure(fig, output_dir / "stage3_best_delta_vs_baseline.png")

def _stage3_metric_plot_label(row: pd.Series) -> str:
    if row.get("comparison_family") == "Baseline" or row.get("stage") == "Stage 2 baseline":
        return "Baseline 1-hidden"
    variant = str(row.get("model_variant", "advanced"))
    if "fixed_16" in variant:
        return "Advanced 2-hidden fixed 16"
    if "match_lookback" in variant:
        return "Advanced 2-hidden match lookback"
    return variant

def _write_stage3_forecast_comparison(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path,
) -> None:
    if forecasts.empty or metrics.empty:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    best_stage3 = _best_archived_rows(
        metrics[metrics["comparison_family"] == "Advanced MLP"].copy(),
        ["granularity", "candidate_label"],
        "r2",
    )
    baseline = metrics[metrics["comparison_family"] == "Baseline"].copy()
    keep_rows = pd.concat([baseline, best_stage3], ignore_index=True)
    merge_keys = ["stage", "granularity", "candidate_label", "model_variant", "learning_rate_init"]
    selected = forecasts.merge(keep_rows[merge_keys].drop_duplicates(), on=merge_keys, how="inner")
    if selected.empty:
        return
    selected["plot_model"] = selected.apply(_stage3_metric_plot_label, axis=1)
    for (granularity, candidate_label), frame in selected.groupby(["granularity", "candidate_label"]):
        plot_frame = frame.sort_values("ds").groupby("plot_model", group_keys=False).head(300)
        if plot_frame["plot_model"].nunique() < 2:
            continue
        output_scale = _first_forecast_output_scale(plot_frame)
        y_label = "Scaled target" if output_scale == "scaled" else "Target"
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        actual = plot_frame.sort_values("ds").drop_duplicates("ds")
        axes[0].plot(actual["ds"], actual["y"], color="#222222", linewidth=1.2, label="Actual")
        for model_label, model_frame in plot_frame.groupby("plot_model"):
            model_frame = model_frame.sort_values("ds")
            axes[0].plot(model_frame["ds"], model_frame["forecast"], linewidth=1.0, label=model_label)
            axes[1].plot(
                model_frame["ds"],
                (model_frame["forecast"] - model_frame["y"]).abs(),
                linewidth=1.0,
                label=model_label,
            )
        axes[0].set_title(f"{granularity} Forecast Window: Stage 2 Baseline vs Best Stage 3 MLP")
        axes[0].set_ylabel(y_label)
        axes[0].legend(loc="best", fontsize=8)
        axes[1].set_title(f"{candidate_label} absolute forecast error")
        axes[1].set_xlabel("date")
        axes[1].set_ylabel(f"Absolute error ({output_scale})")
        axes[1].legend(loc="best", fontsize=8)
        _save_figure(fig, output_dir / f"{granularity}_{_safe_filename(str(candidate_label))}_baseline_vs_stage3_forecast.png")

def _write_stage3_error_distribution(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path,
) -> None:
    if forecasts.empty or metrics.empty:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    best_stage3 = _best_archived_rows(
        metrics[metrics["comparison_family"] == "Advanced MLP"].copy(),
        ["granularity", "candidate_label"],
        "r2",
    )
    baseline = metrics[metrics["comparison_family"] == "Baseline"].copy()
    keep_rows = pd.concat([baseline, best_stage3], ignore_index=True)
    merge_keys = ["stage", "granularity", "candidate_label", "model_variant", "learning_rate_init"]
    selected = forecasts.merge(keep_rows[merge_keys].drop_duplicates(), on=merge_keys, how="inner")
    if selected.empty:
        return
    selected["plot_model"] = selected.apply(_stage3_metric_plot_label, axis=1)
    selected["absolute_error"] = (selected["forecast"] - selected["y"]).abs()
    selected.to_csv(output_dir / "stage3_best_vs_baseline_absolute_errors.csv", index=False)
    fig, axis = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=selected, x="granularity", y="absolute_error", hue="plot_model", showfliers=False, ax=axis)
    output_scale = _first_forecast_output_scale(selected)
    axis.set_title("Absolute Error Distribution: Stage 2 Baseline vs Best Stage 3 MLP")
    axis.set_xlabel("Granularity")
    axis.set_ylabel(f"Absolute error ({output_scale})")
    axis.legend(loc="best", fontsize=8, title="Model")
    _save_figure(fig, output_dir / "stage3_best_vs_baseline_absolute_error_distribution.png")

def _write_stage3_mlp_report(metrics: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_stage3 = _best_archived_rows(
        metrics[metrics["comparison_family"] == "Advanced MLP"].copy(),
        ["granularity", "candidate_label"],
        "r2",
    )
    baseline = metrics[metrics["comparison_family"] == "Baseline"].copy()
    summary = baseline.merge(
        best_stage3,
        on=["granularity", "candidate_label"],
        suffixes=("_baseline", "_stage3_best"),
    )
    if summary.empty:
        output_path.write_text("# Stage 3 Univariate MLP Comparison\n\nNo comparable metrics were available.\n", encoding="utf-8")
        return
    summary["r2_delta"] = summary["r2_stage3_best"] - summary["r2_baseline"]
    summary["mae_delta"] = summary["mae_stage3_best"] - summary["mae_baseline"]
    improved_rows = summary[summary["r2_delta"] > 0]
    verdict = (
        "Stage 3 MLP improves the baseline for at least one granularity, but the gains are small and not consistent."
        if not improved_rows.empty
        else "Stage 3 MLP does not materially improve the Stage 2 3-minute baseline."
    )
    lines = [
        "# Stage 3 Univariate MLP Comparison",
        "",
        "## Question",
        "Does the advanced two-hidden-layer MLP work better than the Stage 2 one-hidden-layer 3-minute baseline?",
        "",
        "## Short Answer",
        verdict,
        "",
        "## Best Stage 3 Result Per Granularity",
        "",
        "| Granularity | Baseline R2 | Best Stage 3 R2 | R2 Delta | Baseline MAE | Best Stage 3 MAE | MAE Delta | Best Stage 3 Variant |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary.sort_values("granularity").to_dict("records"):
        lines.append(
            "| {granularity} | {r2_base:.4f} | {r2_adv:.4f} | {r2_delta:+.4f} | "
            "{mae_base:.4f} | {mae_adv:.4f} | {mae_delta:+.4f} | {variant} |".format(
                granularity=row["granularity"],
                r2_base=float(row["r2_baseline"]),
                r2_adv=float(row["r2_stage3_best"]),
                r2_delta=float(row["r2_delta"]),
                mae_base=float(row["mae_baseline"]),
                mae_adv=float(row["mae_stage3_best"]),
                mae_delta=float(row["mae_delta"]),
                variant=row["model_variant_stage3_best"],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "- The comparison uses the same top preprocessing candidate per granularity and the same 3-minute forecast horizon.",
            "- Stage 3 changes the MLP architecture, so the relevant comparison is against the Stage 2 3-minute baseline, not against one-step results.",
            "- A useful improvement should increase R2 and reduce MAE/RMSE consistently. Small mixed changes should be treated as inconclusive.",
            "",
            "## Supporting Artifacts",
            "- `metrics/stage3_vs_baseline_r2.png`",
            "- `metrics/stage3_vs_baseline_mae.png`",
            "- `metrics/stage3_vs_baseline_rmse.png`",
            "- `metrics/stage3_best_delta_vs_baseline.png`",
            "- `error_distribution/stage3_best_vs_baseline_absolute_error_distribution.png`",
            "- `forecast_windows/*_baseline_vs_stage3_forecast.png`",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")

def _load_archived_mlp_metrics(run_dir: Path, stage_label: str) -> pd.DataFrame:
    path = run_dir / "tables" / "forecasting_summary" / "univariate_mlp_test_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing MLP metrics table: {path}")
    frame = pd.read_csv(path)
    frame = frame[frame.get("split", "test") == "test"].copy()
    for column in ["mae", "rmse", "r2", "learning_rate_init"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["stage"] = stage_label
    return _best_archived_rows(frame, ["stage", "granularity", "candidate_label"], "r2")

def _load_archived_mlp_forecasts(run_dir: Path, stage_label: str) -> pd.DataFrame:
    candidates = [
        run_dir / "forecasting" / "univariate" / "mlp_forecasts.csv",
        run_dir / "forecasting" / "mlp_forecasts.csv",
    ]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        print(f"[stage-comparison] No archived mlp_forecasts.csv found for {stage_label}: {run_dir}", flush=True)
        return pd.DataFrame()
    frame = pd.read_csv(path)
    required = {"ds", "y", "forecast", "granularity", "candidate_label"}
    if not required.issubset(frame.columns):
        print(f"[stage-comparison] Forecast file is missing required columns: {path}", flush=True)
        return pd.DataFrame()
    frame["ds"] = pd.to_datetime(frame["ds"], errors="coerce")
    frame["stage"] = stage_label
    for column in ["y", "forecast", "learning_rate_init"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "split" in frame.columns:
        frame = frame[frame["split"] == "test"].copy()
    return frame.dropna(subset=["ds", "y", "forecast"])

def _write_archived_stage_metric_comparisons(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "stage_mlp_candidate_metrics.csv", index=False)

    wide = _build_stage_metric_delta_frame(metrics)
    if wide.empty:
        return

    wide.to_csv(output_dir / "horizon_impact_summary.csv", index=False)

    stage_values = list(metrics["stage"].dropna().astype(str).unique()) if "stage" in metrics.columns else []
    stage_a = stage_values[0] if len(stage_values) >= 1 else "1step"
    stage_b = stage_values[1] if len(stage_values) >= 2 else "3min"

    r2_value_vars = [column for column in [f"r2_{stage_a}", f"r2_{stage_b}"] if column in wide.columns]
    if r2_value_vars:
        r2_long = wide.melt(
            id_vars=["granularity", "candidate_label"],
            value_vars=r2_value_vars,
            var_name="stage",
            value_name="r2",
        )
        r2_long["stage"] = r2_long["stage"].str.replace("r2_", "", regex=False)

        fig, axis = plt.subplots(figsize=(10, 5))
        sns.barplot(data=r2_long, x="granularity", y="r2", hue="stage", ax=axis)
        axis.set_title("R2 By Forecast Horizon")
        axis.set_xlabel("Granularity")
        axis.set_ylabel("R2")
        axis.legend(loc="best", fontsize=8, title="Horizon")
        _save_figure(fig, output_dir / "defense_r2_by_horizon.png")

    if "r2_drop" in wide.columns:
        fig, axis = plt.subplots(figsize=(10, 5))
        sns.barplot(
            data=wide.sort_values("granularity"),
            x="granularity",
            y="r2_drop",
            hue="candidate_label",
            dodge=False,
            ax=axis,
        )
        axis.set_title("R2 Decrease From One-Step To 3-Minute Forecast Horizon")
        axis.set_xlabel("Granularity")
        axis.set_ylabel("R2 drop")
        axis.legend(loc="best", fontsize=8, title="Candidate")
        _save_figure(fig, output_dir / "defense_r2_drop_by_granularity.png")

    increase_columns = [column for column in ["mae_increase_factor", "rmse_increase_factor"] if column in wide.columns]
    if increase_columns:
        error_long = wide.melt(
            id_vars=["granularity", "candidate_label"],
            value_vars=increase_columns,
            var_name="metric",
            value_name="increase_factor",
        )
        fig, axis = plt.subplots(figsize=(10, 5))
        sns.barplot(data=error_long, x="granularity", y="increase_factor", hue="metric", ax=axis)
        axis.set_title("Error Increase From One-Step To 3-Minute Forecast Horizon")
        axis.set_xlabel("Granularity")
        axis.set_ylabel("3min error / 1step error")
        axis.legend(loc="best", fontsize=8, title="Metric")
        _save_figure(fig, output_dir / "defense_error_increase_factor.png")

    runtime_col = None
    for candidate in ["training_seconds", "runtime_seconds", "fit_seconds"]:
        if candidate in metrics.columns:
            runtime_col = candidate
            break

    if runtime_col is not None and "stage" in metrics.columns:
        runtime_wide = metrics.pivot_table(
            index=["granularity", "candidate_label"],
            columns="stage",
            values=runtime_col,
            aggfunc="first",
        ).reset_index()

        value_vars = [stage for stage in [stage_a, stage_b] if stage in runtime_wide.columns]
        if value_vars:
            runtime_long = runtime_wide.melt(
                id_vars=["granularity", "candidate_label"],
                value_vars=value_vars,
                var_name="stage",
                value_name="runtime_seconds",
            ).dropna(subset=["runtime_seconds"])

            if not runtime_long.empty:
                fig, axis = plt.subplots(figsize=(10, 5))
                sns.barplot(data=runtime_long, x="granularity", y="runtime_seconds", hue="stage", ax=axis)
                axis.set_title("Runtime By Forecast Horizon")
                axis.set_xlabel("Granularity")
                axis.set_ylabel("Seconds")
                axis.legend(loc="best", fontsize=8, title="Horizon")
                _save_figure(fig, output_dir / "defense_runtime_by_horizon.png")
                
def _build_stage_metric_delta_frame(metrics: pd.DataFrame) -> pd.DataFrame:
    required = {"stage", "granularity", "candidate_label", "mae", "rmse", "r2"}
    if not required.issubset(metrics.columns) or metrics["stage"].nunique() != 2:
        return pd.DataFrame()
    stages = list(metrics["stage"].drop_duplicates())
    stage_a, stage_b = stages[0], stages[1]
    wide = metrics.pivot_table(
        index=["granularity", "candidate_label"],
        columns="stage",
        values=["mae", "rmse", "r2"],
        aggfunc="first",
    )
    wide.columns = [f"{metric}_{stage}" for metric, stage in wide.columns]
    wide = wide.reset_index()
    wide["stage_a"] = stage_a
    wide["stage_b"] = stage_b
    wide["r2_drop"] = wide[f"r2_{stage_a}"] - wide[f"r2_{stage_b}"]
    wide["mae_increase_factor"] = wide[f"mae_{stage_b}"] / wide[f"mae_{stage_a}"]
    wide["rmse_increase_factor"] = wide[f"rmse_{stage_b}"] / wide[f"rmse_{stage_a}"]
    return wide

def _write_archived_stage_forecast_comparisons(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path,
) -> None:
    if forecasts.empty or metrics.empty:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_keys = [
        column
        for column in ["stage", "granularity", "candidate_label", "model_variant", "learning_rate_init"]
        if column in metrics.columns
    ]
    selected = forecasts.merge(metrics[metric_keys].drop_duplicates(), on=metric_keys, how="inner")
    if selected.empty:
        selected = forecasts[forecasts["candidate_label"].isin(metrics["candidate_label"].unique())].copy()

    for (granularity, candidate_label), frame in selected.groupby(["granularity", "candidate_label"]):
        plot_frame = frame.sort_values("ds").groupby("stage", group_keys=False).head(300)
        if plot_frame.empty or plot_frame["stage"].nunique() < 2:
            continue
        output_scale = _first_forecast_output_scale(plot_frame)
        y_label = "Scaled target" if output_scale == "scaled" else "Target"
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        first_stage = plot_frame["stage"].iloc[0]
        actual = plot_frame[plot_frame["stage"] == first_stage].sort_values("ds")
        axes[0].plot(actual["ds"], actual["y"], color="#222222", linewidth=1.2, label="Actual")
        for stage, stage_frame in plot_frame.groupby("stage"):
            stage_frame = stage_frame.sort_values("ds")
            axes[0].plot(stage_frame["ds"], stage_frame["forecast"], linewidth=1.0, label=stage)
            axes[1].plot(stage_frame["ds"], (stage_frame["forecast"] - stage_frame["y"]).abs(), linewidth=1.0, label=stage)
        axes[0].set_title(f"{granularity} Baseline MLP Forecasts: One-Step vs 3-Minute Horizon")
        axes[0].set_ylabel(y_label)
        axes[0].legend(loc="best", fontsize=8)
        axes[1].set_title(f"{candidate_label} absolute forecast error")
        axes[1].set_xlabel("date")
        axes[1].set_ylabel(f"Absolute error ({output_scale})")
        axes[1].legend(loc="best", fontsize=8)
        _save_figure(fig, output_dir / f"defense_{granularity}_{_safe_filename(str(candidate_label))}_forecast_window.png")

def _write_archived_stage_error_distribution(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path,
) -> None:
    if forecasts.empty or metrics.empty:
        return
    required = {"stage", "granularity", "candidate_label", "y", "forecast"}
    if not required.issubset(forecasts.columns):
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = forecasts[forecasts["candidate_label"].isin(metrics["candidate_label"].unique())].copy()
    if selected.empty:
        return
    selected["absolute_error"] = (selected["forecast"] - selected["y"]).abs()
    selected.to_csv(output_dir / "stage_forecast_absolute_errors.csv", index=False)
    fig, axis = plt.subplots(figsize=(11, 5))
    sns.boxplot(
        data=selected,
        x="granularity",
        y="absolute_error",
        hue="stage",
        showfliers=False,
        ax=axis,
    )
    output_scale = _first_forecast_output_scale(selected)
    axis.set_title("Absolute Forecast Error Distribution By Horizon")
    axis.set_xlabel("Granularity")
    axis.set_ylabel(f"Absolute error ({output_scale})")
    axis.legend(loc="best", fontsize=8)
    _save_figure(fig, output_dir / "defense_absolute_error_distribution.png")

def _best_archived_rows(frame: pd.DataFrame, group_columns: list[str], metric: str) -> pd.DataFrame:
    ascending = metric != "r2"
    tie_columns = [column for column in ["rmse", "mae"] if column in frame.columns and column != metric]
    sort_columns = group_columns + [metric] + tie_columns
    sort_ascending = [True] * len(group_columns) + [ascending] + [True] * len(tie_columns)
    return frame.sort_values(sort_columns, ascending=sort_ascending).groupby(group_columns, as_index=False).head(1)

def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows available._"
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{float(value):.3f}")
        else:
            display[column] = display[column].fillna("").astype(str)
    headers = [str(column).replace("_", " ").title() for column in display.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in display.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)

def _write_stage3_univariate_metric_panels(comparison: pd.DataFrame, output_path: Path) -> None:
    required = {"granularity", "model_family", "mae", "rmse", "r2"}
    if comparison.empty or not required.issubset(comparison.columns):
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    sns.barplot(data=comparison, x="granularity", y="r2", hue="model_family", ax=axes[0])
    axes[0].set_title("R2 Across Model Families")
    axes[0].set_xlabel("Granularity")
    axes[0].set_ylabel("R2")
    axes[0].legend(loc="best", fontsize=8, title="Model family")

    long_errors = comparison.melt(
        id_vars=["granularity", "model_family"],
        value_vars=["mae", "rmse"],
        var_name="metric",
        value_name="value",
    )
    sns.barplot(data=long_errors, x="granularity", y="value", hue="metric", ax=axes[1])
    axes[1].set_title("Error Metrics Across Granularities")
    axes[1].set_xlabel("Granularity")
    axes[1].set_ylabel("Error")
    axes[1].legend(loc="best", fontsize=8, title="Metric")

    _save_figure(fig, output_path)

def _write_stage3_univariate_r2_by_model(comparison: pd.DataFrame, output_path: Path) -> None:
    required = {"granularity", "model_family", "r2"}
    if comparison.empty or not required.issubset(comparison.columns):
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.lineplot(
        data=comparison.sort_values(["model_family", "granularity"]),
        x="granularity",
        y="r2",
        hue="model_family",
        marker="o",
        linewidth=1.8,
        ax=axes[0],
    )
    axes[0].set_title("Stage 3 R2 Across Granularities")
    axes[0].set_xlabel("Granularity")
    axes[0].set_ylabel("Best R2")
    axes[0].legend(loc="best", fontsize=8, title="Model family")

    if "runtime_seconds" in comparison.columns:
        sns.scatterplot(
            data=comparison,
            x="runtime_seconds",
            y="r2",
            hue="model_family",
            style="granularity",
            s=90,
            ax=axes[1],
        )
        axes[1].set_title("Runtime Vs Accuracy")
        axes[1].set_xlabel("Runtime seconds")
        axes[1].set_ylabel("R2")
        axes[1].legend(loc="best", fontsize=8)
    else:
        axes[1].set_visible(False)

    _save_figure(fig, output_path)

def _stage3_best_r2_rows(
    metrics_path: Path,
    model_family: str,
    exclude_prefix: str | None = None,
    exclude_family: str | None = None,
) -> list[dict[str, Any]]:
    if not metrics_path.exists():
        return []
    frame = pd.read_csv(metrics_path)
    if frame.empty or "r2" not in frame.columns or "granularity" not in frame.columns:
        return []
    if exclude_prefix is not None and "model" in frame.columns:
        frame = frame[~frame["model"].astype(str).str.startswith(exclude_prefix)].copy()
    if exclude_family is not None and "smoothing_model_family" in frame.columns:
        frame = frame[~frame["smoothing_model_family"].astype(str).eq(exclude_family)].copy()
    frame = frame[pd.to_numeric(frame["r2"], errors="coerce").notna()].copy()
    if frame.empty:
        return []
    best = frame.sort_values(["granularity", "r2"], ascending=[True, False]).groupby("granularity", as_index=False).head(1)
    rows = []
    for row in best.to_dict("records"):
        configuration = row.get("model_variant", row.get("model", ""))
        if model_family == "ARIMA":
            configuration = f"ARIMA({row.get('p')},{row.get('d')},{row.get('q')})"
        elif model_family == "ETS":
            alpha = row.get("alpha", "")
            beta = row.get("beta", "")
            alpha_text = "" if pd.isna(alpha) else f" alpha={alpha}"
            beta_text = "" if pd.isna(beta) else f" beta={beta}"
            configuration = f"{row.get('smoothing_model_family', '')}{alpha_text}{beta_text}".strip()
        rows.append(
            {
                "granularity": row.get("granularity"),
                "model_family": model_family,
                "candidate_label": row.get("candidate_label", ""),
                "model": row.get("model", ""),
                "configuration": configuration,
                "mae": row.get("mae"),
                "rmse": row.get("rmse"),
                "r2": row.get("r2"),
                "runtime_seconds": row.get("training_seconds", row.get("fit_seconds")),
            }
        )
    return rows

def _first_forecast_output_scale(frame: pd.DataFrame) -> str:
    if "forecast_output_scale" not in frame.columns:
        return "original"
    values = frame["forecast_output_scale"].dropna()
    if values.empty:
        return "original"
    return str(values.iloc[0])

def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Tight layout not applied.*", category=UserWarning)
        fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


__all__ = [
    "_plot_time_series_groups",
    "_plot_stacked_time_series",
    "_plot_target_granularity_comparison",
    "_plot_heatmap_from_spec",
    "_plot_target_transform_plots",
    "_plot_smoothing_std_summary",
    "_plot_scaling_std_summary",
    "_plot_target_scaling_plots",
    "_first_duration_mask",
    "_plot_smoothing_comparison",
    "_plot_first_difference",
    "_plot_difference_comparison",
    "_build_smoothing_zoom_mask",
    "_steps_for_duration",
    "_downsample_by_step",
    "_safe_filename",
    "dataframe_to_markdown_like",
    "_format_markdown_value",
    "_load_stage_mlp_metrics",
    "_load_stage_mlp_forecasts",
    "_write_stage3_metric_comparison",
    "_stage3_metric_plot_label",
    "_write_stage3_forecast_comparison",
    "_write_stage3_error_distribution",
    "_write_stage3_mlp_report",
    "_load_archived_mlp_metrics",
    "_load_archived_mlp_forecasts",
    "_write_archived_stage_metric_comparisons",
    "_build_stage_metric_delta_frame",
    "_write_archived_stage_forecast_comparisons",
    "_write_archived_stage_error_distribution",
    "_best_archived_rows",
    "_markdown_table",
    "_write_stage3_univariate_metric_panels",
    "_write_stage3_univariate_r2_by_model",
    "_stage3_best_r2_rows",
    "_first_forecast_output_scale",
    "_save_figure",
    "argparse",
    "warnings",
    "Path",
    "Any",
    "matplotlib",
    "plt",
    "pd",
    "sns",
    "plot_acf",
    "plot_pacf",
]
