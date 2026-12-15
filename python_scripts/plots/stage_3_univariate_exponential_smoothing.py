"""Stage 3 exponential-smoothing review plots and summary report writer."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .helpers import _safe_filename, _save_figure, first_forecast_output_scale

from ..reports.helpers import best_metric_rows
from ..reports.exponential_smoothing import write_exponential_smoothing_review_report


def write_stage3_exponential_smoothing_review(stage_dir: Path, output_dir: Path | None = None) -> None:
    """Create offline ETS grid-search plots from saved Stage 3 artifacts."""
    output_root = output_dir or stage_dir / "plots"
    metrics_path = stage_dir / "forecasting" / "exponential_smoothing_metrics.csv"
    parameters_path = stage_dir / "forecasting" / "exponential_smoothing_parameters.csv"
    planning_path = stage_dir / "forecasting" / "exponential_smoothing_planning_summary.csv"
    forecasts_path = stage_dir / "forecasting" / "exponential_smoothing_forecasts.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing exponential-smoothing metrics table: {metrics_path}")

    metrics = pd.read_csv(metrics_path)
    for column in ["alpha", "beta", "gamma", "phi", "mae", "rmse", "r2", "fit_seconds", "rolling_windows"]:
        if column in metrics.columns:
            metrics[column] = pd.to_numeric(metrics[column], errors="coerce")
    parameters = pd.read_csv(parameters_path) if parameters_path.exists() else pd.DataFrame()
    planning = pd.read_csv(planning_path) if planning_path.exists() else pd.DataFrame()
    forecasts = pd.read_csv(forecasts_path) if forecasts_path.exists() else pd.DataFrame()
    if not forecasts.empty and "ds" in forecasts.columns:
        forecasts["ds"] = pd.to_datetime(forecasts["ds"], errors="coerce")
        for column in ["y", "forecast", "alpha", "beta", "gamma", "phi"]:
            if column in forecasts.columns:
                forecasts[column] = pd.to_numeric(forecasts[column], errors="coerce")

    write_exponential_smoothing_grid_plots(metrics, output_root / "grid_search")
    write_exponential_smoothing_best_metric_plots(metrics, output_root / "metrics")
    write_exponential_smoothing_forecast_plots(forecasts, metrics, output_root / "forecast_windows")
    write_exponential_smoothing_review_report(
        metrics,
        parameters,
        planning,
        forecasts,
        output_root / "exponential_smoothing_grid_search_report.md",
    )

def write_exponential_smoothing_grid_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    manual = metrics[metrics["parameter_source"].eq("manual_grid")].copy()
    for candidate_label, frame in manual.groupby("candidate_label", dropna=False):
        safe_candidate = _safe_filename(str(candidate_label))
        ses = frame[frame["smoothing_model_family"].eq("SES")].copy()
        if not ses.empty:
            for metric in ["r2", "mae", "rmse"]:
                if metric not in ses.columns:
                    continue
                plot_frame = ses[pd.to_numeric(ses[metric], errors="coerce").notna()].sort_values("alpha")
                if plot_frame.empty:
                    continue
                fig, axis = plt.subplots(figsize=(8, 4.5))
                sns.lineplot(data=plot_frame, x="alpha", y=metric, marker="o", ax=axis)
                axis.set_title(f"{candidate_label} SES {metric.upper()} By Alpha")
                axis.set_xlabel("alpha")
                axis.set_ylabel(metric.upper())
                _save_figure(fig, output_dir / f"{safe_candidate}_ses_{metric}_by_alpha.png")

        holt = frame[frame["smoothing_model_family"].eq("Holt")].copy()
        if holt.empty:
            continue
        for metric, cmap, fmt in [("r2", "viridis", ".3f"), ("mae", "mako_r", ".3f"), ("rmse", "mako_r", ".3f")]:
            if metric not in holt.columns:
                continue
            plot_frame = holt[pd.to_numeric(holt[metric], errors="coerce").notna()].copy()
            if plot_frame.empty:
                continue
            grid = plot_frame.pivot_table(index="alpha", columns="beta", values=metric, aggfunc="first")
            fig, axis = plt.subplots(figsize=(9, 6))
            sns.heatmap(grid, annot=True, fmt=fmt, cmap=cmap, ax=axis)
            axis.set_title(f"{candidate_label} Holt {metric.upper()} Grid")
            axis.set_xlabel("beta")
            axis.set_ylabel("alpha")
            _save_figure(fig, output_dir / f"{safe_candidate}_holt_{metric}_alpha_beta_heatmap.png")

def write_exponential_smoothing_best_metric_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    scored = metrics[pd.to_numeric(metrics.get("r2"), errors="coerce").notna()].copy()
    if scored.empty:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    model_scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    best = best_metric_rows(model_scored, ["candidate_label"], "r2")
    # Use one winning smoothing model per candidate. The persistence comparison is rendered separately.
    best.to_csv(output_dir / "best_exponential_smoothing_by_candidate.csv", index=False)
    for metric in ["r2", "mae", "rmse"]:
        if metric not in best.columns:
            continue
        fig, axis = plt.subplots(figsize=(11, 5))
        sns.barplot(data=best, x="candidate_label", y=metric, hue="smoothing_model_family", ax=axis)
        axis.set_title(f"Best Exponential Smoothing {metric.upper()} By Candidate")
        axis.set_xlabel("Candidate")
        axis.set_ylabel(metric.upper())
        axis.tick_params(axis="x", rotation=20)
        axis.legend(loc="best", fontsize=8, title="Family")
        _save_figure(fig, output_dir / f"best_exponential_smoothing_{metric}_by_candidate.png")

    persistence = scored[scored["model"].astype(str).str.startswith("Persistence")].copy()
    if persistence.empty:
        return
    compare = pd.concat(
        [
            best.assign(comparison_model="Best exponential smoothing"),
            persistence.assign(comparison_model="Persistence"),
        ],
        ignore_index=True,
    )
    for metric in ["r2", "mae", "rmse"]:
        if metric not in compare.columns:
            continue
        fig, axis = plt.subplots(figsize=(11, 5))
        sns.barplot(data=compare, x="candidate_label", y=metric, hue="comparison_model", ax=axis)
        axis.set_title(f"Exponential Smoothing vs Persistence {metric.upper()}")
        axis.set_xlabel("Candidate")
        axis.set_ylabel(metric.upper())
        axis.tick_params(axis="x", rotation=20)
        axis.legend(loc="best", fontsize=8, title="Model")
        _save_figure(fig, output_dir / f"exponential_smoothing_vs_persistence_{metric}.png")

def write_exponential_smoothing_forecast_plots(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path,
    max_points: int = 300,
) -> None:
    if forecasts.empty or metrics.empty:
        return
    scored = metrics[pd.to_numeric(metrics.get("r2"), errors="coerce").notna()].copy()
    if scored.empty:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    best = best_metric_rows(scored, ["candidate_label"], "r2")
    merge_keys = ["candidate_label", "model"]
    selected = forecasts.merge(best[merge_keys].drop_duplicates(), on=merge_keys, how="inner")
    if selected.empty:
        return
    for candidate_label, frame in selected.groupby("candidate_label"):
        plot_frame = frame.sort_values("ds").head(max_points).copy()
        if plot_frame.empty:
            continue
        output_scale = first_forecast_output_scale(plot_frame)
        y_label = "Scaled target" if output_scale == "scaled" else "Target"
        model_name = str(plot_frame["model"].iloc[0])
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        axes[0].plot(plot_frame["ds"], plot_frame["y"], color="#222222", linewidth=1.2, label="Actual")
        axes[0].plot(plot_frame["ds"], plot_frame["forecast"], color="#1f4b99", linewidth=1.0, label=model_name)
        axes[0].set_title(f"{candidate_label} Best Exponential Smoothing Forecast Window")
        axes[0].set_ylabel(y_label)
        axes[0].legend(loc="best", fontsize=8)
        axes[1].plot(
            plot_frame["ds"],
            plot_frame["forecast"] - plot_frame["y"],
            color="#b24d2b",
            linewidth=1.0,
            label="forecast - actual",
        )
        axes[1].axhline(0.0, color="#333333", linewidth=0.8)
        axes[1].set_title("Forecast Error")
        axes[1].set_xlabel("date")
        axes[1].set_ylabel(f"Error ({output_scale})")
        axes[1].legend(loc="best", fontsize=8)
        _save_figure(fig, output_dir / f"{_safe_filename(str(candidate_label))}_best_exponential_smoothing_forecast.png")
