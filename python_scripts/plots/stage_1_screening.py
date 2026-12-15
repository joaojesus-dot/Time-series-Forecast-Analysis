"""Stage 1/MLP screening and neural training diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .helpers import _downsample_by_step, _safe_filename, _save_figure, first_forecast_output_scale


def write_univariate_metric_comparison(metrics: pd.DataFrame, output_path: Path) -> None:
    if metrics.empty or "r2" not in metrics.columns:
        return
    plot_frame = metrics.copy()
    plot_frame = plot_frame[pd.notna(plot_frame["r2"])]
    if plot_frame.empty:
        return
    if "candidate_label" not in plot_frame.columns:
        plot_frame["candidate_label"] = plot_frame.get("granularity", "candidate").astype(str)
    if "model_variant" not in plot_frame.columns:
        plot_frame["model_variant"] = plot_frame.get("model", plot_frame["model_family"]).astype(str)
    elif "model" in plot_frame.columns:
        plot_frame["model_variant"] = plot_frame["model_variant"].where(
            plot_frame["model_variant"].notna(),
            plot_frame["model"],
        )
    plot_frame["comparison_label"] = (
        plot_frame["model_family"].astype(str) + " | " + plot_frame["model_variant"].astype(str)
    )
    plot_frame = plot_frame.sort_values(["candidate_label", "comparison_label"])

    height = max(5, 0.38 * plot_frame["candidate_label"].nunique() + 2)
    fig, axis = plt.subplots(figsize=(15, height))
    sns.barplot(
        data=plot_frame,
        y="candidate_label",
        x="r2",
        hue="comparison_label",
        ax=axis,
        orient="h",
    )
    axis.set(title="Univariate Test R2 By Candidate", xlabel="R2", ylabel="Candidate")
    axis.legend(loc="best", fontsize=8, title="Model")
    _save_figure(fig, output_path)

def write_univariate_forecast_overlays(
    arima_forecasts: pd.DataFrame,
    mlp_forecasts: pd.DataFrame,
    output_dir: Path,
    max_points: int = 600,
) -> None:
    if mlp_forecasts.empty or "granularity" not in mlp_forecasts.columns or "split" not in mlp_forecasts.columns:
        return
    if arima_forecasts.empty or "granularity" not in arima_forecasts.columns:
        return

    for granularity in sorted(set(mlp_forecasts["granularity"].dropna())):
        mlp_test = mlp_forecasts[
            (mlp_forecasts["granularity"] == granularity) & (mlp_forecasts["split"] == "test")
        ].copy()
        arima_test = arima_forecasts[arima_forecasts["granularity"] == granularity].copy()
        if mlp_test.empty or arima_test.empty:
            continue

        plot_dates = mlp_test["ds"].head(max_points)
        arima_zoom = arima_test[arima_test["ds"].isin(plot_dates)]
        mlp_zoom = mlp_test.head(max_points)
        output_scale = first_forecast_output_scale(mlp_zoom, arima_zoom)
        y_label = "Scaled target" if output_scale == "scaled" else "Target"

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        axes[0].plot(mlp_zoom["ds"], mlp_zoom["y"], color="#222222", linewidth=1.1, label="actual")
        axes[0].plot(arima_zoom["ds"], arima_zoom["forecast"], linewidth=1.0, label="ARIMA")
        axes[0].plot(mlp_zoom["ds"], mlp_zoom["forecast"], linewidth=1.0, label="MLP")
        axes[0].set_title(f"{granularity} - Test Forecast Comparison")
        axes[0].set_ylabel(y_label)
        axes[0].legend(loc="upper right", fontsize=8)

        if not arima_zoom.empty:
            axes[1].plot(arima_zoom["ds"], arima_zoom["forecast"] - arima_zoom["y"], linewidth=1.0, label="ARIMA")
        axes[1].plot(mlp_zoom["ds"], mlp_zoom["forecast"] - mlp_zoom["y"], linewidth=1.0, label="MLP")
        axes[1].axhline(0, color="#333333", linewidth=0.8)
        axes[1].set(title="Forecast Error", xlabel="date", ylabel=f"Forecast - actual ({output_scale})")
        axes[1].legend(loc="upper right", fontsize=8)
        _save_figure(fig, output_dir / f"{granularity}_univariate_forecast_overlay.png")

def write_historical_model_metric_plots(history_frame: pd.DataFrame, output_dir: Path) -> None:
    if history_frame.empty:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    test_history = history_frame[history_frame["split"] == "test"].copy()
    if test_history.empty:
        return

    write_historical_metric_leaderboard(test_history, output_dir / "historical_test_metric_leaderboard.png")
    for model_key, model_frame in test_history.groupby("model_key"):
        model_key_text = str(model_key)
        write_model_history_plot(model_key_text, model_frame, output_dir / f"{model_key_text}_test_history.png")

def write_historical_metric_leaderboard(history_frame: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for axis, metric in zip(axes, ["mae", "rmse"]):
        sns.barplot(
            data=history_frame,
            x="run_label",
            y=metric,
            hue="model_label",
            ax=axis,
        )
        axis.set(title=f"Historical Test {metric.upper()} By Run", xlabel="Run", ylabel=metric.upper())
        axis.tick_params(axis="x", rotation=45)
        axis.legend(loc="upper right", fontsize=8)
    _save_figure(fig, output_path)

def write_test_comparison_metric_plots(
    test_results: pd.DataFrame,
    output_dir: Path,
) -> None:
    if test_results.empty:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    if "model_variant" in test_results.columns and test_results["model_variant"].nunique() > 1:
        ordered = test_results.sort_values(["granularity", "candidate_label", "model_variant"]).copy()
        for metric in ["mae", "rmse", "r2"]:
            if metric not in ordered.columns:
                continue
            fig, axis = plt.subplots(figsize=(12, 5))
            sns.barplot(data=ordered, x="candidate_label", y=metric, hue="model_variant", ax=axis)
            axis.set(title=f"Model Variant Comparison - {metric.upper()}", xlabel="Candidate", ylabel=metric.upper())
            axis.tick_params(axis="x", rotation=45)
            axis.legend(loc="best", fontsize=8, title="Variant")
            _save_figure(fig, output_dir / f"model_variant_{metric}_comparison.png")

    _write_screening_diagnostics(test_results, output_dir)

    sort_cols = [
        column
        for column in ["difference_order", "training_smoothing_window", "learning_rate_init"]
        if column in test_results.columns
    ]

    if "granularity" not in test_results.columns:
        return

    for granularity, frame in test_results.groupby("granularity"):
        ordered = frame.sort_values(sort_cols).copy() if sort_cols else frame.copy()

        if "candidate_label" in ordered.columns:
            ordered["candidate_short"] = ordered["candidate_label"].str.replace(f"{granularity}_", "", regex=False)

        for metric in ["mae", "rmse", "r2"]:
            if metric not in ordered.columns:
                continue

            fig, axis = plt.subplots(figsize=(13, 5))
            sns.lineplot(
                data=ordered,
                x="candidate_short" if "candidate_short" in ordered.columns else "candidate_label",
                y=metric,
                hue="learning_rate_init" if "learning_rate_init" in ordered.columns else None,
                marker="o",
                ax=axis,
            )
            axis.set(title=f"{granularity} - {metric.upper()} by preprocessing candidate", xlabel="Candidate", ylabel=metric.upper())
            axis.tick_params(axis="x", rotation=60)
            axis.legend(loc="best", fontsize=8)

            _save_figure(fig, output_dir / f"{granularity}_{metric}_by_candidate.png")


def _write_screening_diagnostics(test_results: pd.DataFrame, output_dir: Path) -> None:
    # Prefer held-out rows for the screening charts when the saved table identifies a test split.
    screening = test_results
    if "split" in screening.columns:
        test_only = screening[screening["split"].astype(str).eq("test")].copy()
        if not test_only.empty:
            screening = test_only

    required = {"r2", "granularity", "candidate_label"}
    if not required.issubset(screening.columns):
        return
    screening = screening.assign(r2=pd.to_numeric(screening["r2"], errors="coerce"))
    screening = screening.dropna(subset=["r2", "granularity", "candidate_label"])
    if screening.empty:
        return

    def _display_granularity(value: Any) -> str:
        value_text = str(value)
        lower = value_text.lower()
        if lower.endswith("1min") or "1min" in lower:
            return "1min"
        if lower.endswith("30s") or "30s" in lower:
            return "30s"
        if lower.endswith("raw") or lower == "raw":
            return "raw"
        return value_text

    def _candidate_short(row: pd.Series) -> str:
        candidate = str(row["candidate_label"])
        granularity = str(row["granularity"])
        display_granularity = str(row["granularity_display"])
        for prefix in [
            f"{granularity}_",
            f"subset_B_{display_granularity}_",
            f"{display_granularity}_",
            "subset_B_",
        ]:
            if candidate.startswith(prefix):
                return candidate.replace(prefix, "", 1)
        return candidate

    screening["granularity_display"] = screening["granularity"].map(_display_granularity)
    screening["candidate_short"] = screening.apply(_candidate_short, axis=1)

    smoothing_column = next(
        (column for column in ("training_smoothing_window", "smoothing_window") if column in screening.columns),
        None,
    )
    screening["smoothing_label"] = (
        np.where(screening[smoothing_column].astype(str).eq("none"), "no smoothing", "smoothed")
        if smoothing_column
        else "candidate"
    )

    preferred_order = ["raw", "30s", "1min"]
    available = list(dict.fromkeys(screening["granularity_display"].astype(str).tolist()))
    granularities = [item for item in preferred_order if item in available]
    granularities.extend([item for item in available if item not in granularities])

    if granularities:
        fig, axes = plt.subplots(1, len(granularities), figsize=(6 * len(granularities), 5))
        axes = list(axes) if len(granularities) > 1 else [axes]

        for axis, granularity in zip(axes, granularities):
            frame = (
                screening[screening["granularity_display"].astype(str).eq(granularity)]
                .sort_values("r2", ascending=False)
                .head(8)
            )
            if frame.empty:
                axis.set_visible(False)
                continue

            sns.barplot(
                data=frame,
                y="candidate_short",
                x="r2",
                hue="smoothing_label",
                orient="h",
                ax=axis,
            )
            axis.set(title=f"{granularity} - R2 ranking", xlabel="R2", ylabel="")
            axis.legend(loc="best", fontsize=8, title="")

        _save_figure(fig, output_dir / "screening_r2_ranking_by_granularity.png")

    runtime_col = next(
        (column for column in ("training_seconds", "runtime_seconds", "fit_seconds") if column in screening.columns),
        None,
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    if runtime_col is not None:
        sns.scatterplot(
            data=screening,
            x=runtime_col,
            y="r2",
            hue="granularity_display",
            style="learning_rate_init" if "learning_rate_init" in screening.columns else None,
            s=70,
            ax=axes[0],
        )
        axes[0].set(title="Runtime vs accuracy", xlabel="Training seconds", ylabel="R2")
        axes[0].legend(loc="best", fontsize=8, title="Granularity")
    else:
        axes[0].set_visible(False)

    if "learning_rate_init" in screening.columns:
        sns.boxplot(data=screening, x="learning_rate_init", y="r2", ax=axes[1], color="#4c72b0")
        axes[1].set(title="Learning-rate robustness", xlabel="Learning rate", ylabel="R2")
    else:
        axes[1].set_visible(False)

    _save_figure(fig, output_dir / "screening_runtime_and_learning_rate.png")


def write_mlp_training_diagnostic_plots(
    training_history: pd.DataFrame,
    test_comparison: pd.DataFrame,
    output_dir: Path,
    max_points: int = 1200,
    model_label: str = "MLP",
) -> None:
    if training_history.empty:
        return
    required_columns = {"granularity", "candidate_label", "learning_rate_init", "step", "train_loss"}
    if not required_columns.issubset(training_history.columns):
        return

    write_mlp_grouped_training_curves(
        training_history,
        output_dir / "loss_curves",
        "loss",
        max_points=max_points,
        model_label=model_label,
    )
    write_mlp_grouped_training_curves(
        training_history,
        output_dir / "learning_curves",
        "learning",
        max_points=max_points,
        model_label=model_label,
    )
    write_mlp_convergence_line_plots(
        training_history,
        output_dir / "convergence_by_candidate",
        max_points=max_points,
        model_label=model_label,
    )
    write_mlp_training_summary_plot(training_history, test_comparison, output_dir / "training_summary.png")

def write_mlp_grouped_training_curves(
    training_history: pd.DataFrame,
    output_dir: Path,
    curve_type: str,
    max_points: int = 1200,
    model_label: str = "MLP",
) -> None:
    required_columns = {"granularity", "candidate_label", "learning_rate_init", "step", "train_loss"}
    if training_history.empty or not required_columns.issubset(training_history.columns):
        return
    output_dir.mkdir(parents=True, exist_ok=True)

    group_columns = ["granularity", "candidate_label"]
    if "model_variant" in training_history.columns:
        group_columns.append("model_variant")
    group_columns.append("learning_rate_init")

    plot_frame = training_history.copy()
    if "model_variant" not in plot_frame.columns:
        plot_frame["model_variant"] = "mlp"
    if curve_type == "learning":
        if "best_train_loss" in plot_frame.columns:
            plot_frame["curve_value"] = plot_frame["best_train_loss"]
        else:
            plot_frame["curve_value"] = plot_frame.sort_values("step").groupby(group_columns)["train_loss"].cummin()
        y_label = "Best loss so far"
        title_suffix = "Learning Curves"
        filename_suffix = "learning_curves"
    else:
        plot_frame["curve_value"] = plot_frame.get("train_loss_rolling", plot_frame["train_loss"])
        y_label = "Rolling train loss"
        title_suffix = "Loss Curves"
        filename_suffix = "loss_curves"

    plot_frame["curve_label"] = (
        plot_frame["model_variant"].astype(str)
        + " | lr="
        + plot_frame["learning_rate_init"].map(lambda value: f"{float(value):g}")
    )
    for granularity, frame in plot_frame.groupby("granularity"):
        curve_frames = [
            _downsample_by_step(curve_frame.sort_values("step"), max_points)
            for _curve_label, curve_frame in frame.groupby(["candidate_label", "curve_label"])
        ]
        granularity_frame = pd.concat(curve_frames, ignore_index=True) if curve_frames else pd.DataFrame()
        if granularity_frame.empty:
            continue
        fig, axis = plt.subplots(figsize=(14, 6))
        sns.lineplot(
            data=granularity_frame,
            x="step",
            y="curve_value",
            hue="curve_label",
            style="candidate_label",
            ax=axis,
            linewidth=1.2,
        )
        axis.set(title=f"{granularity} {model_label} {title_suffix}", xlabel="Training step", ylabel=y_label)
        axis.legend(loc="best", fontsize=8, title="Configuration")
        _save_figure(fig, output_dir / f"{granularity}_{filename_suffix}.png")

def write_mlp_convergence_line_plots(
    training_history: pd.DataFrame,
    output_dir: Path,
    max_points: int = 1200,
    model_label: str = "MLP",
) -> None:
    if training_history.empty:
        return
    required_columns = {"granularity", "candidate_label", "learning_rate_init", "step", "train_loss"}
    if not required_columns.issubset(training_history.columns):
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_frame = training_history.copy()
    plot_frame["loss_for_plot"] = plot_frame.get("train_loss_rolling", plot_frame["train_loss"])
    if "model_variant" not in plot_frame.columns:
        plot_frame["model_variant"] = "mlp"
    plot_frame["curve_label"] = (
        "layers="
        + plot_frame.get("num_layers", plot_frame["model_variant"]).astype(str)
        + " | lr="
        + plot_frame["learning_rate_init"].map(lambda value: f"{float(value):g}")
    )

    groups = list(plot_frame.groupby(["granularity", "candidate_label"]))
    if not groups:
        return
    fig, axes = plt.subplots(len(groups), 1, figsize=(14, max(4, 3.8 * len(groups))), sharex=False)
    if len(groups) == 1:
        axes = [axes]

    for axis, ((granularity, candidate_label), frame) in zip(axes, groups):
        curve_frames = [
            _downsample_by_step(curve_frame.sort_values("step"), max_points)
            for _curve_label, curve_frame in frame.groupby("curve_label")
        ]
        candidate_frame = pd.concat(curve_frames, ignore_index=True) if curve_frames else pd.DataFrame()
        if candidate_frame.empty:
            continue

        sns.lineplot(
            data=candidate_frame,
            x="step",
            y="loss_for_plot",
            hue="curve_label",
            ax=axis,
            linewidth=1.2,
        )
        axis.set(title=f"{granularity} - {candidate_label} {model_label} Training Convergence", xlabel="Training step", ylabel="Rolling train loss")
        axis.legend(loc="best", fontsize=8, title="Configuration")
    _save_figure(fig, output_dir / "all_candidates_convergence.png")

def write_mlp_training_summary_plot(
    training_history: pd.DataFrame,
    test_comparison: pd.DataFrame,
    output_path: Path,
) -> None:
    if training_history.empty:
        return
    group_columns = ["granularity", "candidate_label"]
    if "model_variant" in training_history.columns:
        group_columns.append("model_variant")
    group_columns.append("learning_rate_init")
    # Keep one final row per configuration. Its best_train_loss is the minimum recorded during training.
    final_loss = (
        training_history.sort_values("step")
        .groupby(group_columns, as_index=False)
        .tail(1)[group_columns + ["train_loss", "best_train_loss"]]
        .rename(columns={"train_loss": "final_train_loss"})
    )
    if final_loss.empty:
        return

    summary = final_loss.copy()
    if not test_comparison.empty and set(group_columns + ["mae"]).issubset(test_comparison.columns):
        metric_columns = [column for column in ["mae", "rmse", "r2"] if column in test_comparison.columns]
        metrics = test_comparison[group_columns + metric_columns].copy()
        summary = summary.merge(metrics, on=group_columns, how="left")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.scatterplot(
        data=summary,
        x="final_train_loss",
        y="best_train_loss",
        hue="granularity",
        style="learning_rate_init",
        ax=axes[0],
    )
    axes[0].set(title="Final Loss vs Best Loss", xlabel="Final train loss", ylabel="Best train loss")
    axes[0].legend(loc="best", fontsize=8)

    if "mae" in summary.columns and summary["mae"].notna().any():
        sns.scatterplot(
            data=summary,
            x="best_train_loss",
            y="mae",
            hue="granularity",
            style="learning_rate_init",
            ax=axes[1],
        )
        axes[1].set(title="Best Train Loss vs Test MAE", xlabel="Best train loss", ylabel="Test MAE")
        axes[1].legend(loc="best", fontsize=8)
    else:
        sns.scatterplot(
            data=summary,
            x="learning_rate_init",
            y="best_train_loss",
            hue="granularity",
            ax=axes[1],
        )
        axes[1].set(title="Best Train Loss By Learning Rate", xlabel="Learning rate", ylabel="Best train loss")
        axes[1].legend(loc="best", fontsize=8)
    _save_figure(fig, output_path)

def write_model_history_plot(model_key: str, model_frame: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    ordered = model_frame.sort_values(["granularity", "run_created_at", "run_id"])
    for axis, metric in zip(axes, ["mae", "rmse"]):
        sns.barplot(data=ordered, x="run_label", y=metric, hue="granularity", ax=axis)
        axis.set(title=f"{model_key} Test {metric.upper()} Across Runs", xlabel="Run", ylabel=metric.upper())
        axis.tick_params(axis="x", rotation=45)
        axis.legend(loc="upper right", fontsize=8)
    _save_figure(fig, output_path)


def write_univariate_comparison_plots(
    arima_metrics: pd.DataFrame,
    mlp_test_comparison: pd.DataFrame,
    arima_forecasts: pd.DataFrame,
    mlp_forecasts: pd.DataFrame,
    output_dir: Path,
    exponential_smoothing_metrics: pd.DataFrame | None = None,
    exponential_smoothing_forecasts: pd.DataFrame | None = None,
    lstm_test_comparison: pd.DataFrame | None = None,
    lstm_forecasts: pd.DataFrame | None = None,
) -> None:
    """Write human-facing comparison plots for univariate model review."""
    metric_frames = []
    if not arima_metrics.empty:
        metric_frames.append(arima_metrics.assign(model_family="ARIMA", split="test"))
    if exponential_smoothing_metrics is not None and not exponential_smoothing_metrics.empty:
        metric_frames.append(exponential_smoothing_metrics.assign(model_family="Exponential Smoothing", split="test"))
    if not mlp_test_comparison.empty and "split" in mlp_test_comparison.columns:
        test_mlp_metrics = mlp_test_comparison[mlp_test_comparison["split"] == "test"].copy()
        if not test_mlp_metrics.empty:
            metric_frames.append(test_mlp_metrics.assign(model_family="MLP"))
    if lstm_test_comparison is not None and not lstm_test_comparison.empty and "split" in lstm_test_comparison.columns:
        test_lstm_metrics = lstm_test_comparison[lstm_test_comparison["split"] == "test"].copy()
        if not test_lstm_metrics.empty:
            metric_frames.append(test_lstm_metrics.assign(model_family="LSTM"))
    if metric_frames:
        comparable_metrics = pd.concat(metric_frames, ignore_index=True)
        write_univariate_metric_comparison(comparable_metrics, output_dir / "univariate_metric_comparison.png")
    write_univariate_forecast_overlays(arima_forecasts, mlp_forecasts, output_dir)
    del exponential_smoothing_forecasts
    del lstm_forecasts


def write_test_comparison_plots(
    candidate_forecasts: pd.DataFrame,
    output_dir: Path,
    max_points: int = 600,
) -> None:
    if candidate_forecasts.empty:
        return
    required_columns = {"granularity", "candidate_label", "ds", "y", "forecast"}
    if not required_columns.issubset(candidate_forecasts.columns):
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    group_columns = ["granularity", "candidate_label"]
    if "model_variant" in candidate_forecasts.columns:
        group_columns.append("model_variant")
    if "learning_rate_init" in candidate_forecasts.columns:
        group_columns.append("learning_rate_init")

    for group_values, frame in candidate_forecasts.groupby(group_columns):
        group_data = dict(zip(group_columns, group_values if isinstance(group_values, tuple) else (group_values,)))
        granularity = group_data["granularity"]
        candidate_label = group_data["candidate_label"]
        model_variant = str(group_data.get("model_variant", ""))
        learning_rate_init = group_data.get("learning_rate_init")
        learning_rate_label = f"lr={learning_rate_init:g}" if learning_rate_init is not None else ""
        plot_frame = frame.sort_values("ds").head(max_points).copy()
        if plot_frame.empty:
            continue
        output_scale = (
            str(plot_frame["forecast_output_scale"].iloc[0])
            if "forecast_output_scale" in plot_frame.columns
            else "original"
        )
        y_label = "Scaled target" if output_scale == "scaled" else "Target"

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        axes[0].plot(plot_frame["ds"], plot_frame["y"], color="#222222", linewidth=1.1, label="actual")
        axes[0].plot(plot_frame["ds"], plot_frame["forecast"], color="#1f4b99", linewidth=1.0, label="forecast")
        title_parts = [part for part in [model_variant, learning_rate_label] if part]
        title_suffix = f" - {' - '.join(title_parts)}" if title_parts else ""
        axes[0].set_title(f"{granularity} - {candidate_label}{title_suffix} Test Comparison")
        axes[0].set_ylabel(y_label)
        axes[0].legend(loc="upper right", fontsize=8)

        axes[1].plot(
            plot_frame["ds"],
            plot_frame["forecast"] - plot_frame["y"],
            color="#b24d2b",
            linewidth=1.0,
            label="forecast - actual",
        )
        axes[1].axhline(0, color="#333333", linewidth=0.8)
        axes[1].set(title="Test Comparison Error", xlabel="date", ylabel=f"Forecast - actual ({output_scale})")
        axes[1].legend(loc="upper right", fontsize=8)

        safe_label = str(candidate_label).replace("/", "-").replace("\\", "-")
        safe_variant = _safe_filename(model_variant) if model_variant else ""
        safe_lr = learning_rate_label.replace("=", "_").replace(".", "p")
        filename_parts = [safe_label, safe_variant, safe_lr, "test_comparison"]
        filename = "_".join(part for part in filename_parts if part) + ".png"
        _save_figure(fig, output_dir / str(granularity) / filename)


def write_univariate_neural_diagnostics(
    mlp_results: dict[str, pd.DataFrame],
    lstm_results: dict[str, pd.DataFrame],
    plots_dir: Path,
) -> None:
    """Write the shared MLP/LSTM diagnostics from the tables returned by each run."""
    for family, results in (("mlp", mlp_results), ("lstm", lstm_results)):
        # Preserve the original MLP output paths used by archived reviews.
        prefix = "" if family == "mlp" else f"{family}_"
        test_metrics = results[f"{family}_test_comparison"]
        write_test_comparison_metric_plots(test_metrics, plots_dir / f"{prefix}test_comparison_metrics")
        write_test_comparison_plots(results[f"{family}_forecasts"], plots_dir / f"{prefix}test_comparison")
        write_mlp_training_diagnostic_plots(
            results[f"{family}_training_history"],
            test_metrics,
            plots_dir / f"{prefix}training_diagnostics",
            model_label=family.upper(),
        )
