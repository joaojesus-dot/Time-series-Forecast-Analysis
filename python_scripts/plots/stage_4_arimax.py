from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .helpers import _save_figure, read_optional_csv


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
    # Load companion results once so the forecast, error and metric panels can reuse them.
    lstm_dir = stage4_current_root_from_arimax_output(output_dir) / "multivariate_lstm" / "forecasting"
    lstm_metrics = read_optional_csv(lstm_dir / "multivariate_lstm_metrics.csv")
    lstm_forecasts = read_optional_csv(lstm_dir / "multivariate_lstm_forecasts.csv")

    forecast_overlays = output_dir / "forecast_overlays"
    comparison_root = stage4_models_root_from_arimax_plots(forecast_overlays)
    comparison_lstm_dir = comparison_root / "multivariate_lstm" / "forecasting"
    # Historical standalone callers used a different fallback root for this panel.
    comparison_lstm_forecasts = lstm_forecasts
    if not forecasts.empty and not metrics.empty and comparison_lstm_dir.resolve() != lstm_dir.resolve():
        comparison_lstm_forecasts = read_optional_csv(comparison_lstm_dir / "multivariate_lstm_forecasts.csv")
    write_arimax_comparative_forecast_overlays(forecasts, metrics, comparison_lstm_forecasts, forecast_overlays)
    write_arimax_absolute_error_distribution(
        forecasts, metrics, lstm_forecasts, output_dir / "error_distribution" / "arimax_absolute_errors.png",
    )
    write_arimax_baseline_metric_plot(metrics, baseline, output_dir / "metrics" / "arimax_baseline_comparison.png")
    write_arimax_stage4_comparison_plot(
        metrics, baseline, lstm_metrics, output_dir / "metrics" / "arimax_lstm_univariate_comparison.png",
    )
    write_arimax_metric_panel(metrics, baseline, lstm_metrics, output_dir / "metrics" / "arimax_metric_panel.png")
    write_stage4_final_model_comparison(metrics, baseline, lstm_metrics, output_dir)
    write_stage4_improvement_over_univariate(metrics, baseline, lstm_metrics, output_dir)
    write_stage4_final_error_metric_comparison(metrics, baseline, lstm_metrics, output_dir)
    write_stage4_absolute_error_distribution(forecasts, metrics, lstm_forecasts, output_dir)
    write_stage4_final_forecast_overlay(forecasts, metrics, lstm_forecasts, output_dir)
    write_stage4_final_decision_summary(metrics, baseline, output_dir)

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
        _save_figure(fig, output_dir / f"{feature_set}_r2_grid.png")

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
        _save_figure(fig, output_dir / f"{feature_set}_best_arimax_forecast.png")

def write_arimax_comparative_forecast_overlays(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    lstm_forecasts: pd.DataFrame,
    output_dir: Path,
    max_points: int = 500,
) -> None:
    """Overlay best ARIMAX with comparable Stage 4 LSTM and univariate ARIMA forecasts."""
    if forecasts.empty or metrics.empty:
        return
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
        _save_figure(fig, output_dir / f"{feature_set}_arimax_lstm_univariate_forecast.png")

def write_arimax_absolute_error_distribution(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    lstm_forecasts: pd.DataFrame,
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
    _save_figure(fig, output_path)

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

        _save_figure(fig, output_path)
        return

    fig, axis = plt.subplots(figsize=(8, 4))
    sns.barplot(data=best, x="feature_set", y="r2", ax=axis, color="#4c72b0")
    axis.set_title("Best Stage 4 ARIMAX R2")
    axis.set_xlabel("Feature set")
    axis.set_ylabel("R2")

    _save_figure(fig, output_path)

def write_arimax_stage4_comparison_plot(
    metrics: pd.DataFrame, baseline: dict[str, Any], lstm_metrics: pd.DataFrame, output_path: Path,
) -> None:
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

    _save_figure(fig, output_path)

def write_arimax_metric_panel(
    metrics: pd.DataFrame, baseline: dict[str, Any], lstm_metrics: pd.DataFrame, output_path: Path,
) -> None:
    rows = build_stage4_metric_comparison_rows(metrics, baseline, lstm_metrics)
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

    _save_figure(fig, output_path)

def build_stage4_metric_comparison_rows(
    metrics: pd.DataFrame,
    baseline: dict[str, Any],
    lstm_metrics: pd.DataFrame,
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

def stage4_current_root_from_arimax_output(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    for parent in [resolved, *resolved.parents]:
        if parent.name == "stage_4_multivariate_models":
            return parent
    return output_dir.parent.parent


def best_scored_arimax_by_feature(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty or "r2" not in metrics.columns:
        return pd.DataFrame()

    frame = metrics.copy()
    if "fit_status" in frame.columns:
        frame = frame[frame["fit_status"].astype(str).eq("scored")].copy()
    if "model" in frame.columns:
        frame = frame[~frame["model"].astype(str).str.startswith("Persistence")].copy()

    frame["r2"] = pd.to_numeric(frame["r2"], errors="coerce")
    frame["rmse"] = pd.to_numeric(frame.get("rmse"), errors="coerce")
    frame["mae"] = pd.to_numeric(frame.get("mae"), errors="coerce")
    frame = frame.dropna(subset=["r2"])

    if frame.empty:
        return pd.DataFrame()

    return (
        frame.sort_values(["feature_set", "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby("feature_set", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )


def write_stage4_final_model_comparison(
    arimax_metrics: pd.DataFrame,
    baseline: dict[str, Any],
    lstm_metrics: pd.DataFrame,
    output_dir: Path,
) -> None:
    rows: list[dict[str, Any]] = []

    arimax_best = best_scored_arimax_by_feature(arimax_metrics)
    for row in arimax_best.to_dict("records"):
        rows.append(
            {
                "model_family": "ARIMAX",
                "feature_set": row.get("feature_set", ""),
                "r2": row.get("r2"),
            }
        )

    if not lstm_metrics.empty and "r2" in lstm_metrics.columns:
        for row in lstm_metrics.to_dict("records"):
            rows.append(
                {
                    "model_family": "Multivariate LSTM",
                    "feature_set": row.get("feature_set", ""),
                    "r2": row.get("r2"),
                }
            )

    if not rows:
        return

    frame = pd.DataFrame(rows).dropna(subset=["r2"])

    fig, axis = plt.subplots(figsize=(10, 5))
    sns.barplot(data=frame, x="feature_set", y="r2", hue="model_family", ax=axis)

    if isinstance(baseline, dict) and "r2" in baseline:
        axis.axhline(
            float(baseline["r2"]),
            linestyle="--",
            linewidth=1.0,
            color="#333333",
            label="Best univariate baseline",
        )

    axis.set_title("Stage 4 - Final Multivariate Model Comparison")
    axis.set_xlabel("Feature set")
    axis.set_ylabel("R2")
    axis.legend(loc="best", fontsize=8)

    _save_figure(fig, output_dir / "metrics" / "stage4_final_model_comparison.png")


def write_stage4_improvement_over_univariate(
    arimax_metrics: pd.DataFrame,
    baseline: dict[str, Any],
    lstm_metrics: pd.DataFrame,
    output_dir: Path,
) -> None:
    if not isinstance(baseline, dict) or "r2" not in baseline:
        return

    baseline_r2 = float(baseline["r2"])
    rows: list[dict[str, Any]] = []

    arimax_best = best_scored_arimax_by_feature(arimax_metrics)
    for row in arimax_best.to_dict("records"):
        rows.append(
            {
                "model": f"ARIMAX {row.get('feature_set', '')}",
                "r2_gain": float(row["r2"]) - baseline_r2,
            }
        )

    if not lstm_metrics.empty and "r2" in lstm_metrics.columns:
        for row in lstm_metrics.to_dict("records"):
            rows.append(
                {
                    "model": f"LSTM {row.get('feature_set', '')}",
                    "r2_gain": float(row["r2"]) - baseline_r2,
                }
            )

    if not rows:
        return

    frame = pd.DataFrame(rows)

    fig, axis = plt.subplots(figsize=(10, 4))
    sns.barplot(data=frame, x="model", y="r2_gain", ax=axis, color="#4c72b0")
    axis.axhline(0.0, linewidth=0.9, color="#333333")
    axis.set_title("Stage 4 - Improvement Over Best Univariate Baseline")
    axis.set_xlabel("")
    axis.set_ylabel("R2 gain")
    axis.tick_params(axis="x", rotation=25)

    _save_figure(fig, output_dir / "metrics" / "stage4_improvement_over_univariate.png")


def write_stage4_final_error_metric_comparison(
    arimax_metrics: pd.DataFrame,
    baseline: dict[str, Any],
    lstm_metrics: pd.DataFrame,
    output_dir: Path,
) -> None:
    rows: list[dict[str, Any]] = []

    if isinstance(baseline, dict) and baseline:
        rows.append(
            {
                "model": "Univariate ARIMA",
                "mae": baseline.get("mae"),
                "rmse": baseline.get("rmse"),
                "r2": baseline.get("r2"),
            }
        )

    arimax_best = best_scored_arimax_by_feature(arimax_metrics)
    subset_c_arimax = arimax_best[arimax_best["feature_set"].astype(str).eq("subset_C")]
    if subset_c_arimax.empty and not arimax_best.empty:
        subset_c_arimax = arimax_best.sort_values("r2", ascending=False).head(1)

    for row in subset_c_arimax.to_dict("records"):
        rows.append(
            {
                "model": f"ARIMAX {row.get('feature_set', '')}",
                "mae": row.get("mae"),
                "rmse": row.get("rmse"),
                "r2": row.get("r2"),
            }
        )

    if not lstm_metrics.empty:
        lstm = lstm_metrics.copy()
        if "feature_set" in lstm.columns:
            preferred = lstm[lstm["feature_set"].astype(str).eq("subset_C")]
            if not preferred.empty:
                lstm = preferred
        if "r2" in lstm.columns:
            lstm = lstm.sort_values("r2", ascending=False).head(1)
        for row in lstm.to_dict("records"):
            rows.append(
                {
                    "model": f"LSTM {row.get('feature_set', '')}",
                    "mae": row.get("mae"),
                    "rmse": row.get("rmse"),
                    "r2": row.get("r2"),
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return

    metric_frame = frame.melt(
        id_vars=["model"],
        value_vars=[metric for metric in ["mae", "rmse", "r2"] if metric in frame.columns],
        var_name="metric",
        value_name="value",
    ).dropna(subset=["value"])

    if metric_frame.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for axis, metric in zip(axes, ["mae", "rmse", "r2"]):
        group = metric_frame[metric_frame["metric"].eq(metric)]
        sns.barplot(data=group, x="model", y="value", ax=axis, color="#4c72b0")
        axis.set_title(metric.upper())
        axis.set_xlabel("")
        axis.tick_params(axis="x", rotation=30)

    _save_figure(fig, output_dir / "metrics" / "stage4_final_error_metric_comparison.png")


def write_stage4_absolute_error_distribution(
    arimax_forecasts: pd.DataFrame,
    arimax_metrics: pd.DataFrame,
    lstm_forecasts: pd.DataFrame,
    output_dir: Path,
) -> None:
    rows: list[pd.DataFrame] = []

    arimax_best = best_scored_arimax_by_feature(arimax_metrics)
    subset_c = arimax_best[arimax_best["feature_set"].astype(str).eq("subset_C")]
    if subset_c.empty and not arimax_best.empty:
        subset_c = arimax_best.sort_values("r2", ascending=False).head(1)

    if not subset_c.empty and not arimax_forecasts.empty:
        best_model = str(subset_c.iloc[0].get("model", ""))
        arimax = arimax_forecasts.copy()
        if "model" in arimax.columns and best_model:
            arimax = arimax[arimax["model"].astype(str).eq(best_model)].copy()
        if {"y", "forecast"}.issubset(arimax.columns):
            arimax["absolute_error"] = (arimax["y"] - arimax["forecast"]).abs()
            arimax["model_label"] = "ARIMAX subset_C"
            rows.append(arimax[["absolute_error", "model_label"]])

    if not lstm_forecasts.empty and {"y", "forecast"}.issubset(lstm_forecasts.columns):
        if "feature_set" in lstm_forecasts.columns:
            preferred = lstm_forecasts[lstm_forecasts["feature_set"].astype(str).eq("subset_C")]
            if not preferred.empty:
                lstm_forecasts = preferred
        lstm_forecasts = lstm_forecasts.copy()
        lstm_forecasts["absolute_error"] = (lstm_forecasts["y"] - lstm_forecasts["forecast"]).abs()
        lstm_forecasts["model_label"] = "LSTM subset_C"
        rows.append(lstm_forecasts[["absolute_error", "model_label"]])

    if not rows:
        return

    frame = pd.concat(rows, ignore_index=True).dropna(subset=["absolute_error"])

    fig, axis = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=frame, x="model_label", y="absolute_error", showfliers=False, ax=axis)
    axis.set_title("Stage 4 - Absolute Error Distribution")
    axis.set_xlabel("")
    axis.set_ylabel("Absolute error")
    axis.tick_params(axis="x", rotation=20)

    _save_figure(fig, output_dir / "error_distribution" / "stage4_absolute_error_distribution.png")


def write_stage4_final_forecast_overlay(
    arimax_forecasts: pd.DataFrame,
    arimax_metrics: pd.DataFrame,
    lstm_forecasts: pd.DataFrame,

    output_dir: Path,
    max_points: int = 240,
) -> None:
    rows: list[pd.DataFrame] = []

    arimax_best = best_scored_arimax_by_feature(arimax_metrics)
    subset_c = arimax_best[arimax_best["feature_set"].astype(str).eq("subset_C")]
    if subset_c.empty and not arimax_best.empty:
        subset_c = arimax_best.sort_values("r2", ascending=False).head(1)

    if not subset_c.empty and not arimax_forecasts.empty:
        best_model = str(subset_c.iloc[0].get("model", ""))
        frame = arimax_forecasts.copy()
        if "ds" in frame.columns:
            frame["ds"] = pd.to_datetime(frame["ds"], errors="coerce")
        if "model" in frame.columns and best_model:
            frame = frame[frame["model"].astype(str).eq(best_model)].copy()
        if {"ds", "y", "forecast"}.issubset(frame.columns):
            frame = frame.sort_values("ds").head(max_points)
            frame["model_label"] = "ARIMAX subset_C"
            rows.append(frame[["ds", "y", "forecast", "model_label"]])

    if not lstm_forecasts.empty:
        frame = lstm_forecasts.copy()
        if "ds" in frame.columns:
            frame["ds"] = pd.to_datetime(frame["ds"], errors="coerce")
        if "feature_set" in frame.columns:
            preferred = frame[frame["feature_set"].astype(str).eq("subset_C")]
            if not preferred.empty:
                frame = preferred
        if {"ds", "y", "forecast"}.issubset(frame.columns):
            frame = frame.sort_values("ds").head(max_points)
            frame["model_label"] = "LSTM subset_C"
            rows.append(frame[["ds", "y", "forecast", "model_label"]])

    if not rows:
        return

    combined = pd.concat(rows, ignore_index=True)
    # The overlay draws saved windows. Model lines retain their own timestamps.
    actual = combined.sort_values("ds").drop_duplicates("ds").head(max_points)

    fig, axis = plt.subplots(figsize=(14, 5))
    axis.plot(
        actual["ds"],
        actual["y"],
        color="#222222",
        linewidth=1.4,
        label="Actual",
    )

    for label, frame in combined.groupby("model_label"):
        frame = frame.sort_values("ds").head(max_points)
        axis.plot(
            frame["ds"],
            frame["forecast"],
            linewidth=1.0,
            label=label,
        )

    axis.set_title("Stage 4 - Final Forecast Overlay")
    axis.set_xlabel("Date")
    axis.set_ylabel("Target / transformed target")
    axis.legend(loc="best", fontsize=8)

    _save_figure(fig, output_dir / "forecast_overlays" / "stage4_final_forecast_overlay.png")


def write_stage4_final_decision_summary(
    arimax_metrics: pd.DataFrame,
    baseline: dict[str, Any],
    output_dir: Path,
) -> None:
    rows: list[dict[str, Any]] = []

    if isinstance(baseline, dict) and baseline:
        rows.append(
            {
                "model": "Best univariate",
                "r2": baseline.get("r2"),
            }
        )

    arimax_best = best_scored_arimax_by_feature(arimax_metrics)
    subset_c = arimax_best[arimax_best["feature_set"].astype(str).eq("subset_C")]
    if subset_c.empty and not arimax_best.empty:
        subset_c = arimax_best.sort_values("r2", ascending=False).head(1)

    if not subset_c.empty:
        rows.append(
            {
                "model": "Final ARIMAX subset_C",
                "r2": subset_c.iloc[0].get("r2"),
            }
        )

    if len(rows) < 2:
        return

    frame = pd.DataFrame(rows).dropna(subset=["r2"])

    fig, axis = plt.subplots(figsize=(8, 4))
    sns.barplot(data=frame, x="model", y="r2", ax=axis, color="#4c72b0")
    axis.set_title("Final Decision Summary")
    axis.set_xlabel("")
    axis.set_ylabel("R2")
    axis.tick_params(axis="x", rotation=20)

    if len(frame) >= 2:
        gain = float(frame.iloc[-1]["r2"]) - float(frame.iloc[0]["r2"])
        axis.text(
            0.5,
            max(frame["r2"]) * 0.97,
            f"R2 gain = {gain:.3f}",
            ha="center",
            fontsize=11,
        )

    _save_figure(fig, output_dir / "metrics" / "stage4_final_decision_summary.png")
