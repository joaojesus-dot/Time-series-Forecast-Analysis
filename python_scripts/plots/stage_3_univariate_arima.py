from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from .helpers import *  # noqa: F403

# Stage 3 ARIMA review plots and summary report writer.

def write_stage3_arima_review(stage_dir: Path, output_dir: Path | None = None) -> None:
    """Create offline ARIMA grid-search plots from saved Stage 3 artifacts."""
    output_root = output_dir or stage_dir / "plots"
    metrics_path = stage_dir / "forecasting" / "arima_metrics.csv"
    planning_path = stage_dir / "forecasting" / "arima_planning_summary.csv"
    forecasts_path = stage_dir / "forecasting" / "arima_forecasts.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing ARIMA metrics table: {metrics_path}")

    metrics = pd.read_csv(metrics_path)
    for column in ["p", "d", "q", "mae", "rmse", "r2", "fit_seconds", "timeout_seconds"]:
        if column in metrics.columns:
            metrics[column] = pd.to_numeric(metrics[column], errors="coerce")
    planning = pd.read_csv(planning_path) if planning_path.exists() else pd.DataFrame()
    forecasts = pd.read_csv(forecasts_path) if forecasts_path.exists() else pd.DataFrame()
    if not forecasts.empty and "ds" in forecasts.columns:
        forecasts["ds"] = pd.to_datetime(forecasts["ds"], errors="coerce")
        for column in ["y", "forecast", "p", "d", "q"]:
            if column in forecasts.columns:
                forecasts[column] = pd.to_numeric(forecasts[column], errors="coerce")

    grid_dir = output_root / "grid_search"
    write_arima_grid_heatmaps(metrics, grid_dir)
    write_arima_fit_status_plots(metrics, output_root / "fit_status")
    write_arima_best_metric_plots(metrics, output_root / "metrics")
    write_arima_candidate_forecast_plots(forecasts, metrics, output_root / "forecast_windows")
    write_arima_review_report(metrics, planning, forecasts, output_root / "arima_grid_search_report.md")

def write_arima_grid_heatmaps(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    if "evaluation_mode" not in metrics.columns:
        metrics = metrics.assign(evaluation_mode="direct_test_path")
    model_metrics = metrics[~metrics["model"].astype(str).str.startswith("Persistence")].copy()
    for (candidate_label, evaluation_mode, d_value), frame in model_metrics.groupby(
        ["candidate_label", "evaluation_mode", "d"],
        dropna=False,
    ):
        safe_candidate = _safe_filename(str(candidate_label))
        safe_mode = _safe_filename(str(evaluation_mode))
        status = frame.copy()
        status["status_value"] = status["fit_status"].map({"scored": 1, "failed": 0}).fillna(0)
        status_grid = status.pivot_table(index="p", columns="q", values="status_value", aggfunc="max")
        fig, axis = plt.subplots(figsize=(7, 5))
        sns.heatmap(status_grid, annot=True, fmt=".0f", cmap="RdYlGn", cbar=False, ax=axis)
        axis.set_title(f"{candidate_label} ARIMA Fit Status ({evaluation_mode}, d={d_value})")
        axis.set_xlabel("q")
        axis.set_ylabel("p")
        _save_figure(fig, output_dir / f"{safe_candidate}_{safe_mode}_d{int(d_value)}_fit_status_heatmap.png")

        scored = frame[pd.to_numeric(frame.get("r2"), errors="coerce").notna()].copy()
        for metric, cmap, fmt in [("r2", "viridis", ".3f"), ("mae", "mako_r", ".3f"), ("rmse", "mako_r", ".3f")]:
            if scored.empty or metric not in scored.columns:
                continue
            metric_grid = scored.pivot_table(index="p", columns="q", values=metric, aggfunc="first")
            if metric_grid.empty:
                continue
            fig, axis = plt.subplots(figsize=(7, 5))
            sns.heatmap(metric_grid, annot=True, fmt=fmt, cmap=cmap, ax=axis)
            axis.set_title(f"{candidate_label} ARIMA {metric.upper()} Grid ({evaluation_mode}, d={d_value})")
            axis.set_xlabel("q")
            axis.set_ylabel("p")
            _save_figure(fig, output_dir / f"{safe_candidate}_{safe_mode}_d{int(d_value)}_{metric}_heatmap.png")

def write_arima_fit_status_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty or "fit_status" not in metrics.columns:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    status_counts = metrics.groupby(["candidate_label", "fit_status"], as_index=False).size()
    fig, axis = plt.subplots(figsize=(11, 5))
    sns.barplot(data=status_counts, x="candidate_label", y="size", hue="fit_status", ax=axis)
    axis.set_title("ARIMA Grid Fit Status By Candidate")
    axis.set_xlabel("Candidate")
    axis.set_ylabel("Fit count")
    axis.tick_params(axis="x", rotation=20)
    axis.legend(loc="best", fontsize=8, title="Status")
    _save_figure(fig, output_dir / "arima_fit_status_by_candidate.png")

    if "fit_seconds" in metrics.columns:
        fig, axis = plt.subplots(figsize=(11, 5))
        sns.boxplot(data=metrics, x="candidate_label", y="fit_seconds", hue="fit_status", showfliers=False, ax=axis)
        axis.set_title("ARIMA Fit Time Distribution")
        axis.set_xlabel("Candidate")
        axis.set_ylabel("Fit seconds")
        axis.tick_params(axis="x", rotation=20)
        axis.legend(loc="best", fontsize=8, title="Status")
        _save_figure(fig, output_dir / "arima_fit_time_distribution.png")

def write_arima_best_metric_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    scored = metrics[pd.to_numeric(metrics.get("r2"), errors="coerce").notna()].copy()
    if scored.empty:
        return
    if "evaluation_mode" not in scored.columns:
        scored["evaluation_mode"] = "direct_test_path"
    output_dir.mkdir(parents=True, exist_ok=True)
    arima_scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    best = _best_archived_rows(arima_scored, ["candidate_label", "evaluation_mode"], "r2")
    best.to_csv(output_dir / "best_arima_by_candidate.csv", index=False)
    long = best.melt(
        id_vars=["candidate_label", "evaluation_mode", "model", "p", "d", "q"],
        value_vars=[metric for metric in ["r2", "mae", "rmse"] if metric in best.columns],
        var_name="metric",
        value_name="value",
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, metric in zip(axes, ["r2", "mae", "rmse"]):
        plot_frame = long[long["metric"] == metric]
        if plot_frame.empty:
            axis.axis("off")
            continue
        sns.barplot(data=plot_frame, x="candidate_label", y="value", hue="evaluation_mode", ax=axis)
        axis.set_title(f"Best ARIMA {metric.upper()} By Candidate")
        axis.set_xlabel("Candidate")
        axis.set_ylabel(metric.upper())
        axis.tick_params(axis="x", rotation=25)
        axis.legend(loc="best", fontsize=8, title="Mode")
    _save_figure(fig, output_dir / "best_arima_metrics_by_candidate.png")
    write_arima_evaluation_mode_plots(scored, output_dir)

def write_arima_evaluation_mode_plots(scored: pd.DataFrame, output_dir: Path) -> None:
    arima_scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    if arima_scored.empty:
        return
    best = _best_archived_rows(arima_scored, ["candidate_label", "evaluation_mode"], "r2")
    for metric in ["r2", "mae", "rmse"]:
        if metric not in best.columns:
            continue
        fig, axis = plt.subplots(figsize=(11, 5))
        sns.barplot(data=best, x="candidate_label", y=metric, hue="evaluation_mode", ax=axis)
        axis.set_title(f"Best ARIMA {metric.upper()} By Evaluation Mode")
        axis.set_xlabel("Candidate")
        axis.set_ylabel(metric.upper())
        axis.tick_params(axis="x", rotation=20)
        axis.legend(loc="best", fontsize=8, title="Mode")
        _save_figure(fig, output_dir / f"best_arima_{metric}_by_evaluation_mode.png")

    persistence = scored[scored["model"].astype(str).str.startswith("Persistence")].copy()
    rolling = best[best["evaluation_mode"].eq("rolling_horizon")].copy()
    if persistence.empty or rolling.empty:
        return
    compare = pd.concat(
        [
            rolling.assign(comparison_model="Best rolling ARIMA"),
            persistence.assign(comparison_model="Persistence"),
        ],
        ignore_index=True,
    )
    for metric in ["r2", "mae", "rmse"]:
        if metric not in compare.columns:
            continue
        fig, axis = plt.subplots(figsize=(11, 5))
        sns.barplot(data=compare, x="candidate_label", y=metric, hue="comparison_model", ax=axis)
        axis.set_title(f"Rolling ARIMA vs Persistence {metric.upper()}")
        axis.set_xlabel("Candidate")
        axis.set_ylabel(metric.upper())
        axis.tick_params(axis="x", rotation=20)
        axis.legend(loc="best", fontsize=8, title="Model")
        _save_figure(fig, output_dir / f"rolling_arima_vs_persistence_{metric}.png")

def write_arima_candidate_forecast_plots(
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
    if "evaluation_mode" not in scored.columns:
        scored["evaluation_mode"] = "direct_test_path"
    if "evaluation_mode" not in forecasts.columns:
        forecasts["evaluation_mode"] = "direct_test_path"
    output_dir.mkdir(parents=True, exist_ok=True)
    scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    best = _best_archived_rows(scored, ["candidate_label", "evaluation_mode"], "r2")
    merge_keys = ["candidate_label", "evaluation_mode", "model", "p", "d", "q"]
    selected = forecasts.merge(best[merge_keys].drop_duplicates(), on=merge_keys, how="inner")
    if selected.empty:
        return
    for (candidate_label, evaluation_mode), frame in selected.groupby(["candidate_label", "evaluation_mode"]):
        plot_frame = frame.sort_values("ds").head(max_points).copy()
        if plot_frame.empty:
            continue
        output_scale = _first_forecast_output_scale(plot_frame)
        y_label = "Scaled target" if output_scale == "scaled" else "Target"
        model_name = str(plot_frame["model"].iloc[0])
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        axes[0].plot(plot_frame["ds"], plot_frame["y"], color="#222222", linewidth=1.2, label="Actual")
        axes[0].plot(plot_frame["ds"], plot_frame["forecast"], color="#1f4b99", linewidth=1.0, label=model_name)
        axes[0].set_title(f"{candidate_label} Best ARIMA Forecast Window ({evaluation_mode})")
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
        _save_figure(
            fig,
            output_dir / f"{_safe_filename(str(candidate_label))}_{_safe_filename(str(evaluation_mode))}_best_arima_forecast.png",
        )

def write_arima_review_report(
    metrics: pd.DataFrame,
    planning: pd.DataFrame,
    forecasts: pd.DataFrame,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored = metrics[pd.to_numeric(metrics.get("r2"), errors="coerce").notna()].copy() if not metrics.empty else pd.DataFrame()
    lines = [
        "# Stage 3 ARIMA Grid Search Review",
        "",
        "## Scope",
        "This report is generated from saved Stage 3 ARIMA artifacts. It does not rerun ARIMA.",
        "",
        "## Evaluation Concepts",
        "- `rolling_horizon` repeatedly refits ARIMA using only observations available before each forecast origin, then predicts the 3-minute target. This matches the operational forecasting question.",
        "- `direct_test_path` was used as a diagnostic contrast. It fits ARIMA once on the training split and forecasts the full test period, which showed severe drift on raw data, so it is not part of the final ARIMA grid.",
        "- `Persistence_rolling_horizon` is a separate baseline for rolling mode. It predicts that the future target equals the last available target value.",
        "- Rolling windows are capped by granularity to keep repeated ARIMA refits feasible while preserving coverage across the test period.",
        "",
        "## Fit Status",
        "",
    ]
    if metrics.empty:
        lines.append("No ARIMA metrics were available.")
    else:
        status_counts = metrics["fit_status"].fillna("unknown").value_counts().to_dict()
        lines.extend([f"- `{status}`: {count}" for status, count in status_counts.items()])
    if not planning.empty:
        lines.extend(["", "## Grid Planning", "", "| Candidate | Local Minima Lag | Resolved Max p/q |", "|---|---:|---:|"])
        for row in planning.to_dict("records"):
            lines.append(
                f"| {row.get('candidate_label')} | {row.get('local_minima_lag', '')} | "
                f"{row.get('resolved_max_p_q', '')} |"
            )
    if scored.empty:
        lines.extend(
            [
                "",
                "## Evaluation Metrics",
                "No scored ARIMA fits are available yet. The current metrics table records failed fits only, so metric heatmaps and forecast overlays cannot be produced until ARIMA is rerun after the alignment fix.",
            ]
        )
    else:
        if "evaluation_mode" not in scored.columns:
            scored["evaluation_mode"] = "direct_test_path"
        arima_scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
        best = _best_archived_rows(arima_scored, ["candidate_label", "evaluation_mode"], "r2")
        lines.extend(
            [
                "",
                "## Best ARIMA Per Candidate And Mode",
                "",
                "| Candidate | Mode | Model | R2 | MAE | RMSE |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for row in best.to_dict("records"):
            lines.append(
                f"| {row['candidate_label']} | {row.get('evaluation_mode', '')} | {row['model']} | {float(row['r2']):.4f} | "
                f"{float(row['mae']):.4f} | {float(row['rmse']):.4f} |"
            )
        persistence = scored[scored["model"].astype(str).str.startswith("Persistence")].copy()
        rolling = best[best["evaluation_mode"].eq("rolling_horizon")].copy()
        if not persistence.empty and not rolling.empty:
            lines.extend(
                [
                    "",
                    "## Rolling ARIMA Versus Persistence",
                    "",
                    "| Candidate | Model | R2 | MAE | RMSE |",
                    "|---|---|---:|---:|---:|",
                ]
            )
            comparison = pd.concat(
                [
                    rolling.assign(comparison_model="Best rolling ARIMA"),
                    persistence.assign(comparison_model="Persistence"),
                ],
                ignore_index=True,
            ).sort_values(["candidate_label", "comparison_model"])
            for row in comparison.to_dict("records"):
                lines.append(
                    f"| {row['candidate_label']} | {row['comparison_model']} | {float(row['r2']):.4f} | "
                    f"{float(row['mae']):.4f} | {float(row['rmse']):.4f} |"
                )
    lines.extend(
        [
            "",
            "## Supporting Artifacts",
            "- `grid_search/*_fit_status_heatmap.png`",
            "- `grid_search/*_r2_heatmap.png` when scored fits exist",
            "- `metrics/best_arima_metrics_by_candidate.png` when scored fits exist",
            "- `forecast_windows/*_best_arima_forecast.png` when forecast CSVs exist",
            "",
        ]
    )
    if forecasts.empty:
        lines.append("No `arima_forecasts.csv` file was available when this report was generated.")
    output_path.write_text("\n".join(lines), encoding="utf-8")
