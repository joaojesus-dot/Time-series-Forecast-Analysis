"""Render the Stage 4 LSTM diagnostics from saved forecast, metric and training tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def write_multivariate_lstm_plots(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    training_history: pd.DataFrame,
    baseline: dict[str, Any],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_multivariate_lstm_metric_plot(metrics, baseline, output_dir / "metrics" / "multivariate_lstm_metrics.png")
    write_multivariate_lstm_hyperparameter_plots(metrics, output_dir / "metrics" / "hyperparameter_grid")
    write_multivariate_lstm_forecast_overlays(forecasts, metrics, output_dir / "forecast_overlays")
    write_multivariate_lstm_all_forecast_overlays(forecasts, output_dir / "forecast_overlays")
    write_multivariate_lstm_best_vs_original_forecast_overlays(forecasts, metrics, output_dir / "forecast_overlays")
    write_multivariate_lstm_error_distribution(forecasts, metrics, output_dir / "error_distribution" / "multivariate_lstm_absolute_errors.png")
    write_multivariate_lstm_hyperparameter_effects(metrics, output_dir / "metrics")
    write_multivariate_lstm_loss_curves(training_history, output_dir / "training_diagnostics")

def write_multivariate_lstm_metric_plot(metrics: pd.DataFrame, baseline: dict[str, Any], output_path: Path) -> None:
    if metrics.empty:
        return
    plot_frame = best_multivariate_lstm_by_feature(metrics)
    if plot_frame.empty:
        return
    plot_frame["label"] = plot_frame["feature_set"].astype(str)
    metric_columns = ["r2", "mae", "rmse"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for axis, metric in zip(axes, metric_columns):
        sns.barplot(data=plot_frame, x="label", y=metric, ax=axis, color="#4c72b0")
        axis.set_title(metric.upper())
        axis.set_xlabel("Feature set")
        axis.set_ylabel(metric.upper())
        if metric == "r2" and isinstance(baseline, dict) and "r2" in baseline:
            axis.axhline(float(baseline["r2"]), color="#b44", linestyle="--", linewidth=1.0, label="Best univariate")
            axis.legend(fontsize=8)
    fig.suptitle("Stage 4 Multivariate LSTM Metrics")
    save_figure(fig, output_path)

def write_multivariate_lstm_hyperparameter_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty or "encoder_dropout" not in metrics.columns:
        return
    scored = metrics[pd.to_numeric(metrics.get("r2"), errors="coerce").notna()].copy()
    if scored.empty:
        return
    for feature_set, group in scored.groupby("feature_set", sort=True):
        pivot = group.pivot_table(index="encoder_dropout", columns="learning_rate_init", values="r2", aggfunc="max")
        if pivot.empty:
            continue
        fig, axis = plt.subplots(figsize=(7, 5))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis", ax=axis)
        axis.set_title(f"Stage 4 LSTM R2 Grid - {feature_set}")
        axis.set_xlabel("Learning rate")
        axis.set_ylabel("Encoder dropout")
        save_figure(fig, output_dir / f"{feature_set}_lstm_r2_grid.png")

def write_multivariate_lstm_hyperparameter_effects(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty:
        return
    scored = metrics[pd.to_numeric(metrics.get("r2"), errors="coerce").notna()].copy()
    if scored.empty:
        return
    if "encoder_dropout" in scored.columns:
        fig, axis = plt.subplots(figsize=(9, 4))
        sns.lineplot(
            data=scored,
            x="encoder_dropout",
            y="r2",
            hue="feature_set",
            style="learning_rate_init",
            marker="o",
            ax=axis,
        )
        axis.set_title("Stage 4 LSTM R2 By Dropout And Learning Rate")
        axis.set_xlabel("Encoder dropout")
        axis.set_ylabel("R2")
        save_figure(fig, output_dir / "multivariate_lstm_dropout_lr_effect.png")

    fig, axis = plt.subplots(figsize=(9, 4))
    sns.barplot(data=scored, x="feature_set", y="r2", hue="learning_rate_init", ax=axis)
    axis.set_title("Stage 4 LSTM Learning Rate Effect")
    axis.set_xlabel("Feature set")
    axis.set_ylabel("R2")
    save_figure(fig, output_dir / "multivariate_lstm_learning_rate_effect.png")

def write_multivariate_lstm_forecast_overlays(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path,
    max_points: int = 500,
) -> None:
    if forecasts.empty or metrics.empty:
        return
    best_rows = best_multivariate_lstm_by_feature(metrics)
    for row in best_rows.to_dict("records"):
        feature_set = str(row["feature_set"])
        model_variant = str(row["model_variant"])
        learning_rate = float(row["learning_rate_init"])
        encoder_dropout = float(row.get("encoder_dropout", 0.0))
        group = forecasts[
            (forecasts["feature_set"].astype(str) == feature_set)
            & (forecasts["model_variant"].astype(str) == model_variant)
            & (pd.to_numeric(forecasts["learning_rate_init"], errors="coerce") == learning_rate)
            & (pd.to_numeric(forecasts.get("encoder_dropout", pd.Series([0.0] * len(forecasts))), errors="coerce") == encoder_dropout)
        ].copy()
        if group.empty:
            continue
        zoom = group.sort_values("ds").head(max_points)
        fig, axis = plt.subplots(figsize=(13, 5))
        axis.plot(zoom["ds"], zoom["y"], color="#222222", linewidth=1.0, label="actual")
        axis.plot(zoom["ds"], zoom["forecast"], color="#4c72b0", linewidth=1.0, label="best LSTM")
        axis.set_title(f"Stage 4 LSTM Forecast Overlay - {feature_set}")
        axis.set_xlabel("Date")
        axis.set_ylabel("Scaled target")
        axis.legend(loc="best")
        save_figure(fig, output_dir / f"{feature_set}_forecast_overlay.png")

def write_multivariate_lstm_all_forecast_overlays(
    forecasts: pd.DataFrame,
    output_dir: Path,
    max_points: int = 350,
) -> None:
    if forecasts.empty:
        return
    required = {"feature_set", "ds", "y", "forecast", "model_variant", "learning_rate_init"}
    if not required.issubset(forecasts.columns):
        return
    for feature_set, group in forecasts.groupby("feature_set", sort=True):
        zoom = group.sort_values("ds").groupby(["model_variant", "learning_rate_init"], as_index=False).head(max_points)
        if zoom.empty:
            continue
        actual = zoom.sort_values("ds").drop_duplicates("ds").head(max_points)
        fig, axis = plt.subplots(figsize=(13, 5))
        axis.plot(actual["ds"], actual["y"], color="#222222", linewidth=1.2, label="Actual")
        for (variant, learning_rate), variant_group in zoom.groupby(["model_variant", "learning_rate_init"], sort=True):
            dropout = ""
            if "encoder_dropout" in variant_group.columns:
                dropout = f", dropout={float(pd.to_numeric(variant_group['encoder_dropout'], errors='coerce').iloc[0]):g}"
            label = f"lr={float(learning_rate):g}{dropout}"
            ordered = variant_group.sort_values("ds")
            axis.plot(ordered["ds"], ordered["forecast"], linewidth=0.8, alpha=0.75, label=label)
        axis.set_title(f"Stage 4 LSTM Forecast Grid - {feature_set}")
        axis.set_xlabel("Date")
        axis.set_ylabel("Scaled target")
        axis.legend(loc="best", fontsize=7, ncol=2)
        save_figure(fig, output_dir / f"{feature_set}_all_lstm_forecasts.png")

def write_multivariate_lstm_best_vs_original_forecast_overlays(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path,
    max_points: int = 500,
) -> None:
    if forecasts.empty or metrics.empty:
        return
    best_rows = best_multivariate_lstm_by_feature(metrics)
    for best_row in best_rows.to_dict("records"):
        feature_set = str(best_row["feature_set"])
        group = forecasts[forecasts["feature_set"].astype(str) == feature_set].copy()
        if group.empty:
            continue
        best = select_multivariate_lstm_forecast_by_metric_row(group, best_row)
        original = group[
            (pd.to_numeric(group["learning_rate_init"], errors="coerce") == 0.01)
            & (pd.to_numeric(group.get("encoder_dropout", pd.Series([0.0] * len(group))), errors="coerce") == 0.0)
        ].copy()
        if best.empty:
            continue
        actual = best.sort_values("ds").head(max_points)
        fig, axis = plt.subplots(figsize=(13, 5))
        axis.plot(actual["ds"], actual["y"], color="#222222", linewidth=1.0, label="Actual")
        axis.plot(actual["ds"], actual["forecast"], color="#4c72b0", linewidth=1.0, label="Best tuned LSTM")
        if not original.empty:
            original = original.sort_values("ds").head(max_points)
            axis.plot(original["ds"], original["forecast"], color="#c44e52", linewidth=1.0, label="Original LSTM")
        axis.set_title(f"Stage 4 LSTM Best Tuned Versus Original - {feature_set}")
        axis.set_xlabel("Date")
        axis.set_ylabel("Scaled target")
        axis.legend(loc="best")
        save_figure(fig, output_dir / f"{feature_set}_best_vs_original_lstm_forecast.png")

def select_multivariate_lstm_forecast_by_metric_row(forecasts: pd.DataFrame, row: dict[str, Any]) -> pd.DataFrame:
    selected = forecasts[
        (forecasts["model_variant"].astype(str) == str(row["model_variant"]))
        & (pd.to_numeric(forecasts["learning_rate_init"], errors="coerce") == float(row["learning_rate_init"]))
    ].copy()
    if "encoder_dropout" in forecasts.columns and "encoder_dropout" in row:
        selected = selected[pd.to_numeric(selected["encoder_dropout"], errors="coerce") == float(row["encoder_dropout"])]
    return selected

def write_multivariate_lstm_error_distribution(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    if forecasts.empty or metrics.empty:
        return
    rows = []
    for best_row in best_multivariate_lstm_by_feature(metrics).to_dict("records"):
        feature_set = str(best_row["feature_set"])
        best = select_multivariate_lstm_forecast_by_metric_row(
            forecasts[forecasts["feature_set"].astype(str) == feature_set],
            best_row,
        )
        if not best.empty:
            best = best.copy()
            best["comparison_model"] = f"Best LSTM {feature_set}"
            rows.append(best)
        original = forecasts[
            (forecasts["feature_set"].astype(str) == feature_set)
            & (pd.to_numeric(forecasts["learning_rate_init"], errors="coerce") == 0.01)
            & (pd.to_numeric(forecasts.get("encoder_dropout", pd.Series([0.0] * len(forecasts))), errors="coerce") == 0.0)
        ].copy()
        if not original.empty:
            original["comparison_model"] = f"Original LSTM {feature_set}"
            rows.append(original)
    if not rows:
        return
    errors = pd.concat(rows, ignore_index=True)
    errors["absolute_error"] = (pd.to_numeric(errors["forecast"], errors="coerce") - pd.to_numeric(errors["y"], errors="coerce")).abs()
    errors = errors.dropna(subset=["absolute_error"])
    if errors.empty:
        return
    fig, axis = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=errors, x="comparison_model", y="absolute_error", ax=axis)
    axis.set_title("Stage 4 LSTM Absolute Error Distribution")
    axis.set_xlabel("Model")
    axis.set_ylabel("Absolute error")
    axis.tick_params(axis="x", rotation=25)
    save_figure(fig, output_path)

def best_multivariate_lstm_by_feature(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty or "r2" not in metrics.columns:
        return pd.DataFrame()
    scored = metrics[pd.to_numeric(metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        return pd.DataFrame()
    return (
        scored.sort_values(["feature_set", "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby("feature_set", as_index=False)
        .head(1)
    )

def write_multivariate_lstm_loss_curves(training_history: pd.DataFrame, output_dir: Path) -> None:
    if training_history.empty:
        return
    fig, axis = plt.subplots(figsize=(12, 5))
    for feature_set, group in training_history.groupby("feature_set", sort=True):
        ordered = group.sort_values("step")
        axis.plot(ordered["step"], ordered["train_loss_rolling"], linewidth=1.0, label=str(feature_set))
    axis.set_title("Stage 4 LSTM Training Loss")
    axis.set_xlabel("Training step")
    axis.set_ylabel("Rolling training loss")
    axis.legend(loc="best")
    save_figure(fig, output_dir / "multivariate_lstm_loss_curves.png")

def save_figure(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
