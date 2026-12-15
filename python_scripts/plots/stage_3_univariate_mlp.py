"""Stage 3 MLP-versus-baseline review plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .helpers import _safe_filename, _save_figure, first_forecast_output_scale

from ..reports.helpers import best_metric_rows
from ..reports.stage_3_model_comparison import write_stage3_mlp_report


def compare_stage3_univariate_mlp_to_baseline(
    baseline_dir: Path,
    advanced_dir: Path,
    output_dir: Path,
) -> None:
    # Compare saved test results from the Stage 2 baseline and the Stage 3 MLP grid on matching candidates.
    baseline_metrics = _load_stage_mlp_metrics(baseline_dir, "Stage 2 baseline")
    advanced_metrics = _load_stage_mlp_metrics(advanced_dir, "Stage 3 advanced MLP")
    baseline_metrics["comparison_family"] = "Baseline"
    advanced_metrics["comparison_family"] = "Advanced MLP"
    metrics = pd.concat([baseline_metrics, advanced_metrics], ignore_index=True)
    _write_stage3_metric_comparison(metrics, output_dir / "metrics")

    baseline_forecasts = _load_stage_mlp_forecasts(baseline_dir, "Stage 2 baseline")
    advanced_forecasts = _load_stage_mlp_forecasts(advanced_dir, "Stage 3 advanced MLP")
    forecasts = pd.concat([baseline_forecasts, advanced_forecasts], ignore_index=True)
    _write_stage3_forecast_comparison(forecasts, metrics, output_dir / "forecast_windows")
    _write_stage3_error_distribution(forecasts, metrics, output_dir / "error_distribution")
    write_stage3_mlp_report(metrics, output_dir / "stage3_univariate_mlp_comparison.md")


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
    best_stage3 = best_metric_rows(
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
    best_stage3 = best_metric_rows(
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
        output_scale = first_forecast_output_scale(plot_frame)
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
    best_stage3 = best_metric_rows(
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
    output_scale = first_forecast_output_scale(selected)
    axis.set_title("Absolute Error Distribution: Stage 2 Baseline vs Best Stage 3 MLP")
    axis.set_xlabel("Granularity")
    axis.set_ylabel(f"Absolute error ({output_scale})")
    axis.legend(loc="best", fontsize=8, title="Model")
    _save_figure(fig, output_dir / "stage3_best_vs_baseline_absolute_error_distribution.png")
