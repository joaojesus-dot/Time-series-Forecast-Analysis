from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .helpers import *  # noqa: F403
from .helpers import _save_figure as save_figure

"""Stage 4 ARIMAX plotting and comparison helpers."""

def read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if "ds" in frame.columns:
        frame["ds"] = pd.to_datetime(frame["ds"], errors="coerce")
    return frame

def build_arimax_top_models(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty or "r2" not in metrics.columns:
        return pd.DataFrame()
    scored = metrics[
        (metrics["fit_status"].astype(str) == "scored")
        & (~metrics["model"].astype(str).str.startswith("Persistence"))
        & pd.to_numeric(metrics["r2"], errors="coerce").notna()
    ].copy()
    if scored.empty:
        return pd.DataFrame()
    return (
        scored.sort_values(["feature_set", "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby("feature_set", as_index=False)
        .head(3)
        .reset_index(drop=True)
    )

def write_stage4_arimax_plots(
    metrics: pd.DataFrame,
    forecasts: pd.DataFrame,
    top_models: pd.DataFrame,
    baseline: dict[str, Any],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_arimax_grid_metric_plots(metrics, output_dir / "grid_metrics")
    write_arimax_best_forecast_overlays(forecasts, top_models, output_dir / "forecast_overlays")
    write_arimax_comparative_forecast_overlays(forecasts, metrics, output_dir / "forecast_overlays")
    write_arimax_absolute_error_distribution(forecasts, metrics, output_dir / "error_distribution" / "arimax_absolute_errors.png")
    write_arimax_baseline_metric_plot(metrics, baseline, output_dir / "metrics" / "arimax_baseline_comparison.png")
    write_arimax_stage4_comparison_plot(metrics, baseline, output_dir / "metrics" / "arimax_lstm_univariate_comparison.png")
    write_arimax_metric_panel(metrics, baseline, output_dir / "metrics" / "arimax_metric_panel.png")

def write_arimax_grid_metric_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty:
        return
    scored = metrics[
        (metrics["fit_status"].astype(str) == "scored")
        & (~metrics["model"].astype(str).str.startswith("Persistence"))
    ].copy()
    for feature_set, group in scored.groupby("feature_set", sort=True):
        pivot = group.pivot_table(index="p", columns="q", values="r2", aggfunc="max")
        if pivot.empty:
            continue
        fig, axis = plt.subplots(figsize=(7, 5))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis", ax=axis)
        axis.set_title(f"ARIMAX R2 Grid - {feature_set}")
        save_figure(fig, output_dir / f"{feature_set}_r2_grid.png")

def write_arimax_best_forecast_overlays(forecasts: pd.DataFrame, top_models: pd.DataFrame, output_dir: Path) -> None:
    if forecasts.empty or top_models.empty:
        return
    for row in top_models.groupby("feature_set", as_index=False).head(1).to_dict("records"):
        feature_set = str(row["feature_set"])
        model = str(row["model"])
        group = forecasts[(forecasts["feature_set"] == feature_set) & (forecasts["model"] == model)].copy()
        if group.empty:
            continue
        zoom = group.sort_values("ds").head(500)
        fig, axis = plt.subplots(figsize=(13, 5))
        axis.plot(zoom["ds"], zoom["y"], color="#222222", linewidth=1.0, label="actual")
        axis.plot(zoom["ds"], zoom["forecast"], color="#4c72b0", linewidth=1.0, label=model)
        axis.set_title(f"Best ARIMAX Forecast Overlay - {feature_set}")
        axis.set_xlabel("Date")
        axis.set_ylabel("Scaled target")
        axis.legend(loc="best")
        save_figure(fig, output_dir / f"{feature_set}_best_arimax_forecast.png")

def write_arimax_comparative_forecast_overlays(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path,
    max_points: int = 500,
) -> None:
    """Overlay best ARIMAX with comparable Stage 4 LSTM and univariate ARIMA forecasts."""
    if forecasts.empty or metrics.empty:
        return
    lstm_forecasts = read_optional_csv(stage4_models_root_from_arimax_plots(output_dir) / "multivariate_lstm" / "forecasting" / "multivariate_lstm_forecasts.csv")
    univariate_arima_forecasts = read_optional_csv(
        stage4_models_root_from_arimax_plots(output_dir).parent / "stage_3_advanced_models" / "univariate_arima" / "forecasting" / "arima_forecasts.csv"
    )
    best_rows = best_scored_arimax_by_feature(metrics)
    for row in best_rows.to_dict("records"):
        feature_set = str(row["feature_set"])
        model = str(row["model"])
        arimax_group = forecasts[(forecasts["feature_set"] == feature_set) & (forecasts["model"] == model)].copy()
        if arimax_group.empty:
            continue
        plot_frame = arimax_group.sort_values("ds").head(max_points)
        fig, axis = plt.subplots(figsize=(13, 5))
        axis.plot(plot_frame["ds"], plot_frame["y"], color="#222222", linewidth=1.0, label="Actual")
        axis.plot(plot_frame["ds"], plot_frame["forecast"], color="#4c72b0", linewidth=1.0, label=f"ARIMAX {model}")

        if not lstm_forecasts.empty and "feature_set" in lstm_forecasts.columns:
            lstm_group = lstm_forecasts[lstm_forecasts["feature_set"].astype(str).eq(feature_set)].copy()
            if not lstm_group.empty:
                lstm_group = lstm_group.sort_values("ds").head(max_points)
                axis.plot(lstm_group["ds"], lstm_group["forecast"], color="#55a868", linewidth=1.0, label="Stage 4 LSTM")

        if not univariate_arima_forecasts.empty:
            univariate_group = select_univariate_arima_baseline_forecast(univariate_arima_forecasts)
            if not univariate_group.empty:
                univariate_group = univariate_group.sort_values("ds").head(max_points)
                axis.plot(
                    univariate_group["ds"],
                    univariate_group["forecast"],
                    color="#c44e52",
                    linewidth=1.0,
                    label="Best univariate ARIMA",
                )

        axis.set_title(f"Stage 4 Forecast Comparison - {feature_set}")
        axis.set_xlabel("Date")
        axis.set_ylabel("Scaled target")
        axis.legend(loc="best", fontsize=8)
        save_figure(fig, output_dir / f"{feature_set}_arimax_lstm_univariate_forecast.png")

def write_arimax_absolute_error_distribution(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Show whether best ARIMAX reduces error spread relative to persistence and available companions."""
    if forecasts.empty or metrics.empty:
        return
    rows = []
    best_rows = best_scored_arimax_by_feature(metrics)
    for row in best_rows.to_dict("records"):
        feature_set = str(row["feature_set"])
        model = str(row["model"])
        group = forecasts[(forecasts["feature_set"] == feature_set) & (forecasts["model"] == model)].copy()
        if not group.empty:
            group["comparison_model"] = f"ARIMAX {feature_set}"
            rows.append(group)
        persistence = forecasts[
            (forecasts["feature_set"] == feature_set) & (forecasts["model"].astype(str).str.startswith("Persistence"))
        ].copy()
        if not persistence.empty:
            persistence["comparison_model"] = f"Persistence {feature_set}"
            rows.append(persistence)

    lstm_forecasts = read_optional_csv(stage4_models_root_from_arimax_plots(output_path) / "multivariate_lstm" / "forecasting" / "multivariate_lstm_forecasts.csv")
    if not lstm_forecasts.empty and {"y", "forecast", "feature_set"}.issubset(lstm_forecasts.columns):
        for feature_set, group in lstm_forecasts.groupby("feature_set", sort=True):
            group = group.copy()
            group["comparison_model"] = f"LSTM {feature_set}"
            rows.append(group)

    if not rows:
        return
    errors = pd.concat(rows, ignore_index=True)
    errors["absolute_error"] = (pd.to_numeric(errors["forecast"], errors="coerce") - pd.to_numeric(errors["y"], errors="coerce")).abs()
    errors = errors.dropna(subset=["absolute_error"])
    if errors.empty:
        return
    fig, axis = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=errors, x="comparison_model", y="absolute_error", ax=axis)
    axis.set_title("Stage 4 Absolute Error Distribution")
    axis.set_xlabel("Model")
    axis.set_ylabel("Absolute error")
    axis.tick_params(axis="x", rotation=25)
    save_figure(fig, output_path)

def write_arimax_baseline_metric_plot(metrics: pd.DataFrame, baseline: dict[str, Any], output_path: Path) -> None:
    if metrics.empty:
        return

    scored = metrics[
        (metrics["fit_status"].astype(str) == "scored")
        & pd.to_numeric(metrics["r2"], errors="coerce").notna()
    ].copy()

    if scored.empty:
        return

    best = (
        scored.sort_values(["feature_set", "r2"], ascending=[True, False])
        .groupby("feature_set", as_index=False)
        .head(1)
    )

    if isinstance(baseline, dict) and "r2" in baseline:
        baseline_r2 = float(baseline["r2"])
        best = best.copy()
        best["r2_gain_vs_univariate"] = best["r2"] - baseline_r2

        fig, axis = plt.subplots(figsize=(8, 4))
        sns.barplot(data=best, x="feature_set", y="r2_gain_vs_univariate", ax=axis, color="#4c72b0")
        axis.axhline(0, color="#333333", linewidth=0.9)
        axis.set_title("ARIMAX Improvement Over Best Univariate Baseline")
        axis.set_xlabel("Feature set")
        axis.set_ylabel("R2 gain")

        save_figure(fig, output_path)
        return

    fig, axis = plt.subplots(figsize=(8, 4))
    sns.barplot(data=best, x="feature_set", y="r2", ax=axis, color="#4c72b0")
    axis.set_title("Best Stage 4 ARIMAX R2")
    axis.set_xlabel("Feature set")
    axis.set_ylabel("R2")

    save_figure(fig, output_path)

def write_arimax_stage4_comparison_plot(metrics: pd.DataFrame, baseline: dict[str, Any], output_path: Path) -> None:
    rows = []

    if not metrics.empty:
        scored = metrics[
            (metrics["fit_status"].astype(str) == "scored")
            & pd.to_numeric(metrics["r2"], errors="coerce").notna()
            & (~metrics["model"].astype(str).str.startswith("Persistence"))
        ].copy()

        if not scored.empty:
            best_arimax = (
                scored.sort_values(["feature_set", "r2", "rmse", "mae"], ascending=[True, False, True, True])
                .groupby("feature_set", as_index=False)
                .head(1)
            )

            for row in best_arimax.to_dict("records"):
                rows.append(
                    {
                        "model_family": "ARIMAX",
                        "feature_set": row["feature_set"],
                        "r2": row["r2"],
                    }
                )

    lstm_metrics_path = (
        stage4_models_root_from_arimax_plots(output_path)
        / "multivariate_lstm"
        / "forecasting"
        / "multivariate_lstm_metrics.csv"
    )

    if lstm_metrics_path.exists():
        lstm_metrics = read_optional_csv(lstm_metrics_path)

        if not lstm_metrics.empty and "r2" in lstm_metrics.columns:
            lstm_scored = lstm_metrics[pd.to_numeric(lstm_metrics["r2"], errors="coerce").notna()].copy()

            for row in lstm_scored.to_dict("records"):
                rows.append(
                    {
                        "model_family": "Multivariate LSTM",
                        "feature_set": row.get("feature_set", ""),
                        "r2": row["r2"],
                    }
                )

    if not rows:
        return

    frame = pd.DataFrame(rows)

    fig, axis = plt.subplots(figsize=(10, 5))
    sns.barplot(data=frame, x="feature_set", y="r2", hue="model_family", ax=axis)

    if isinstance(baseline, dict) and "r2" in baseline:
        axis.axhline(
            float(baseline["r2"]),
            color="#333333",
            linestyle="--",
            linewidth=1.0,
            label="Best univariate ARIMA",
        )

    axis.set_title("Final Stage 4 Model Comparison")
    axis.set_xlabel("Feature set")
    axis.set_ylabel("R2")
    axis.legend(loc="best", fontsize=8)

    save_figure(fig, output_path)

def write_arimax_metric_panel(metrics: pd.DataFrame, baseline: dict[str, Any], output_path: Path) -> None:
    rows = build_stage4_metric_comparison_rows(metrics, baseline, output_path)
    if not rows:
        return

    frame = pd.DataFrame(rows)
    frame = frame[frame["model_label"].ne("Univariate ARIMA")].copy()

    metric_frame = frame.melt(
        id_vars=["model_label"],
        value_vars=[metric for metric in ["r2", "rmse", "mae"] if metric in frame.columns],
        var_name="metric",
        value_name="value",
    ).dropna(subset=["value"])

    if metric_frame.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for axis, metric in zip(axes, ["r2", "rmse", "mae"]):
        group = metric_frame[metric_frame["metric"] == metric]
        sns.barplot(data=group, x="model_label", y="value", ax=axis, color="#4c72b0")
        axis.set_title(metric.upper())
        axis.set_xlabel("")
        axis.tick_params(axis="x", rotation=30)

    save_figure(fig, output_path)

def build_stage4_metric_comparison_rows(
    metrics: pd.DataFrame,
    baseline: dict[str, Any],
    context_path: Path,
) -> list[dict[str, Any]]:
    rows = []
    for row in best_scored_arimax_by_feature(metrics).to_dict("records"):
        rows.append(
            {
                "model_label": f"ARIMAX {row['feature_set']}",
                "r2": row.get("r2"),
                "rmse": row.get("rmse"),
                "mae": row.get("mae"),
            }
        )
    persistence = metrics[
        (metrics.get("fit_status", pd.Series(dtype=str)).astype(str) == "scored")
        & (metrics.get("model", pd.Series(dtype=str)).astype(str).str.startswith("Persistence"))
    ].copy()
    if not persistence.empty:
        for row in persistence.to_dict("records"):
            rows.append(
                {
                    "model_label": f"Persistence {row.get('feature_set', '')}",
                    "r2": row.get("r2"),
                    "rmse": row.get("rmse"),
                    "mae": row.get("mae"),
                }
            )

    lstm_metrics_path = stage4_models_root_from_arimax_plots(context_path) / "multivariate_lstm" / "forecasting" / "multivariate_lstm_metrics.csv"
    if lstm_metrics_path.exists():
        lstm_metrics = read_optional_csv(lstm_metrics_path)
        if not lstm_metrics.empty and "r2" in lstm_metrics.columns:
            for row in lstm_metrics.to_dict("records"):
                rows.append(
                    {
                        "model_label": f"LSTM {row.get('feature_set', '')}",
                        "r2": row.get("r2"),
                        "rmse": row.get("rmse"),
                        "mae": row.get("mae"),
                    }
                )
    if isinstance(baseline, dict) and "r2" in baseline:
        rows.append(
            {
                "model_label": "Best univariate ARIMA",
                "r2": float(baseline["r2"]),
                "rmse": np.nan,
                "mae": np.nan,
            }
        )
    return rows

def best_scored_arimax_by_feature(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty or "r2" not in metrics.columns:
        return pd.DataFrame()
    scored = metrics[
        (metrics["fit_status"].astype(str) == "scored")
        & pd.to_numeric(metrics["r2"], errors="coerce").notna()
        & (~metrics["model"].astype(str).str.startswith("Persistence"))
    ].copy()
    if scored.empty:
        return pd.DataFrame()
    return (
        scored.sort_values(["feature_set", "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby("feature_set", as_index=False)
        .head(1)
    )

def select_univariate_arima_baseline_forecast(forecasts: pd.DataFrame) -> pd.DataFrame:
    if forecasts.empty:
        return pd.DataFrame()
    frame = forecasts.copy()
    if "candidate_label" in frame.columns:
        frame = frame[frame["candidate_label"].astype(str).str.startswith("1min_d1_smooth_none")]
    if "model" in frame.columns:
        p4 = frame[frame["model"].astype(str).eq("ARIMA_p4_d0_q4")]
        if not p4.empty:
            return p4
        non_persistence = frame[~frame["model"].astype(str).str.startswith("Persistence")]
        if not non_persistence.empty:
            return non_persistence
    return frame

def stage4_models_root_from_arimax_plots(path: Path) -> Path:
    """Resolve `current/stage_4_multivariate_models` from a nested ARIMAX plot path."""
    resolved = path.resolve()
    for parent in [resolved, *resolved.parents]:
        if parent.name == "stage_4_multivariate_models":
            return parent
    return path.parent.parent.parent.parent

