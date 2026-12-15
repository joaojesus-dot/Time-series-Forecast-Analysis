"""Final Stage 3 univariate model comparison plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .helpers import _save_figure

from ..reports.stage_3_model_comparison import (
    read_saved_stage3_comparison,
    write_saved_stage3_comparison_report,
)


def write_stage3_univariate_r2_review(stage3_root: Path, output_dir: Path | None = None) -> None:
    output_dir = output_dir or stage3_root / "model_comparison"

    comparison = read_saved_stage3_comparison(stage3_root)
    if comparison.empty:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    comparison = comparison.sort_values(["granularity", "r2"], ascending=[True, False]).reset_index(drop=True)
    comparison.to_csv(output_dir / "stage3_univariate_best_metrics_by_family.csv", index=False)

    _write_stage3_univariate_metric_panels(comparison, output_dir / "stage3_univariate_metrics_by_granularity.png")
    _write_stage3_univariate_r2_by_model(comparison, output_dir / "stage3_univariate_r2_by_model_family.png")
    write_stage3_runtime_vs_accuracy_plot(
        comparison,
        output_dir / "stage3_runtime_vs_accuracy.png",
    )


    # This summary averages the saved family winners that share a candidate, and records how many contribute.
    candidate_summary = (
        comparison.groupby(["granularity", "candidate_label"], as_index=False)
        .agg(
            mean_r2=("r2", "mean"),
            best_r2=("r2", "max"),
            model_family_count=("model_family", "nunique"),
        )
        .sort_values(["mean_r2", "best_r2"], ascending=[False, False])
        .reset_index(drop=True)
    )
    candidate_summary.to_csv(output_dir / "stage3_univariate_candidate_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.barplot(data=candidate_summary, x="granularity", y="mean_r2", ax=axes[0], color="#4c72b0")
    axes[0].set_title("Mean R2 Across Univariate Families")
    axes[0].set_xlabel("Granularity")
    axes[0].set_ylabel("Mean R2")

    sns.barplot(data=candidate_summary, x="granularity", y="best_r2", ax=axes[1], color="#55a868")
    axes[1].set_title("Best R2 By Candidate")
    axes[1].set_xlabel("Granularity")
    axes[1].set_ylabel("Best R2")

    _save_figure(fig, output_dir / "stage3_candidate_summary.png")

    selected_candidate = candidate_summary.iloc[0] if not candidate_summary.empty else None
    if selected_candidate is not None:
        write_stage3_main_candidate_forecast_overlay(
            stage3_root=stage3_root,
            selected_candidate_label=str(selected_candidate["candidate_label"]),
            output_path=output_dir / "stage3_main_candidate_forecast_overlay.png",
        )
    write_saved_stage3_comparison_report(comparison, candidate_summary, output_dir)


def write_stage3_runtime_vs_accuracy_plot(comparison: pd.DataFrame, output_path: Path) -> None:
    required = {"runtime_seconds", "r2", "model_family", "granularity"}
    if comparison.empty or not required.issubset(comparison.columns):
        return

    fig, axis = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=comparison,
        x="runtime_seconds",
        y="r2",
        hue="model_family",
        style="granularity",
        s=90,
        ax=axis,
    )
    axis.set_title("Stage 3 - Runtime Vs Accuracy")
    axis.set_xlabel("Runtime seconds")
    axis.set_ylabel("R2")
    axis.legend(loc="best", fontsize=8)

    _save_figure(fig, output_path)


def write_stage3_main_candidate_forecast_overlay(
    stage3_root: Path,
    selected_candidate_label: str,
    output_path: Path,
    max_points: int = 240,
) -> None:
    forecast_sources = {
        "MLP": stage3_root / "univariate_mlp" / "forecasting" / "mlp_forecasts.csv",
        "ARIMA": stage3_root / "univariate_arima" / "forecasting" / "arima_forecasts.csv",
        "ETS": stage3_root / "univariate_exponential_smoothing" / "forecasting" / "exponential_smoothing_forecasts.csv",
        "LSTM": stage3_root / "univariate_lstm" / "forecasting" / "lstm_forecasts.csv",
    }

    rows: list[pd.DataFrame] = []

    for family, path in forecast_sources.items():
        if not path.exists():
            continue

        frame = pd.read_csv(path)
        if frame.empty:
            continue

        if "ds" in frame.columns:
            frame["ds"] = pd.to_datetime(frame["ds"], errors="coerce")

        if "candidate_label" in frame.columns:
            frame = frame[frame["candidate_label"].astype(str).eq(selected_candidate_label)].copy()

        if family == "ARIMA" and "model" in frame.columns:
            frame = frame[~frame["model"].astype(str).str.startswith("Persistence")].copy()

        if family == "ETS" and "model_family" in frame.columns:
            frame = frame[~frame["model_family"].astype(str).str.lower().eq("persistence")].copy()

        if frame.empty or not {"ds", "y", "forecast"}.issubset(frame.columns):
            continue

        frame = frame.sort_values("ds").head(max_points).copy()
        frame["model_family"] = family
        rows.append(frame[["ds", "y", "forecast", "model_family"]])

    if not rows:
        return

    combined = pd.concat(rows, ignore_index=True)
    # Draw one observed trace. Forecast traces retain each model's saved timestamps.
    actual = combined.sort_values("ds").drop_duplicates("ds").head(max_points)

    fig, axis = plt.subplots(figsize=(14, 5))
    axis.plot(
        actual["ds"],
        actual["y"],
        color="#222222",
        linewidth=1.4,
        label="Actual",
    )

    for family, frame in combined.groupby("model_family"):
        frame = frame.sort_values("ds").head(max_points)
        axis.plot(
            frame["ds"],
            frame["forecast"],
            linewidth=1.0,
            label=family,
        )

    axis.set_title(f"Stage 3 - Main Candidate Forecast Overlay ({selected_candidate_label})")
    axis.set_xlabel("Date")
    axis.set_ylabel("Target / transformed target")
    axis.legend(loc="best", fontsize=8)

    _save_figure(fig, output_path)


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
