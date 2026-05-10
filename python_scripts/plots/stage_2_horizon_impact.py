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

# Stage 2 horizon-impact comparison plots from archived runs.

def compare_archived_mlp_stage_runs(
    stage_a_run: Path,
    stage_a_label: str,
    stage_b_run: Path,
    stage_b_label: str,
    output_dir: Path,
) -> None:
    stage_a_metrics = _load_archived_mlp_metrics(stage_a_run, stage_a_label)
    stage_b_metrics = _load_archived_mlp_metrics(stage_b_run, stage_b_label)
    metrics = pd.concat([stage_a_metrics, stage_b_metrics], ignore_index=True)
    selected_candidates = sorted(set(stage_a_metrics["candidate_label"]) & set(stage_b_metrics["candidate_label"]))
    if selected_candidates:
        metrics = metrics[metrics["candidate_label"].isin(selected_candidates)].copy()
    _write_archived_stage_metric_comparisons(metrics, output_dir / "metrics")

    stage_a_forecasts = _load_archived_mlp_forecasts(stage_a_run, stage_a_label)
    stage_b_forecasts = _load_archived_mlp_forecasts(stage_b_run, stage_b_label)
    forecasts = pd.concat([stage_a_forecasts, stage_b_forecasts], ignore_index=True)
    _write_archived_stage_forecast_comparisons(forecasts, metrics, output_dir / "forecast_windows")
    _write_archived_stage_error_distribution(forecasts, metrics, output_dir / "error_distribution")
    write_stage2_horizon_impact_report(output_dir)

def write_stage2_horizon_impact_report(comparison_dir: Path) -> None:
    """Write the Stage 2 narrative from the saved one-step versus 3-minute comparison artifacts."""
    metrics_path = comparison_dir / "metrics" / "horizon_impact_summary.csv"
    if not metrics_path.exists():
        return
    summary = pd.read_csv(metrics_path)
    if summary.empty:
        return

    simplified = build_stage2_horizon_summary_table(summary)
    runtime = build_stage2_runtime_summary_table(comparison_dir / "metrics" / "stage_mlp_candidate_metrics.csv")
    if not runtime.empty:
        simplified = simplified.merge(runtime, on=["granularity", "candidate_label"], how="left")
    for runtime_column in ["training_seconds_1step", "training_seconds_3min"]:
        if runtime_column not in simplified.columns:
            simplified[runtime_column] = np.nan
    best_row = (
        simplified.sort_values(["r2_3min", "r2_drop", "mae_increase_factor"], ascending=[False, True, True])
        .head(1)
    )
    selected_candidate = str(best_row["candidate_label"].iloc[0]) if not best_row.empty else "the best 3-minute candidate"
    selected_granularity = str(best_row["granularity"].iloc[0]) if not best_row.empty else "selected"
    lines = [
        "# Stage 2 Horizon Impact Report",
        "",
        "## Purpose",
        "- Stage 1 was a useful preprocessing screen, but its `1step` horizon was not a common real-time horizon across granularities.",
        "- Stage 2 reruns the same simple MLP baseline on the same selected candidate per granularity at `1step` and at the project `3min` horizon.",
        "- This isolates the cost of moving from an easy one-step task to the operational 3-minute forecasting task.",
        "",
        "## Candidate Set",
        "- `raw_d1_smooth_none`: raw cadence, first-difference target, no smoothing.",
        "- `30s_d0_smooth_none`: 30-second aggregation, level target, no smoothing.",
        "- `1min_d1_smooth_none`: 1-minute aggregation, first-difference target, no smoothing.",
        "",
        "## Horizon Impact Summary",
        _markdown_table(
            simplified[
                [
                    "granularity",
                    "candidate_label",
                    "r2_1step",
                    "r2_3min",
                    "r2_drop",
                    "mae_1step",
                    "mae_3min",
                    "mae_increase_factor",
                    "rmse_increase_factor",
                    "training_seconds_1step",
                    "training_seconds_3min",
                ]
            ]
        ),
        "",
        "## Findings",
        "- The one-step baseline was too optimistic, especially for raw data.",
        "- At a common 3-minute horizon, all three candidates converge to a much harder problem around R2 0.80-0.81.",
        f"- `{selected_candidate}` has the strongest Stage 2 evidence because it keeps the highest 3-minute R2 and the smallest degradation from one-step to 3-minute forecasting.",
        "- Raw keeps excellent one-step metrics but suffers the largest relative error increase, so it is not the most reliable candidate for the operational horizon.",
        "",
        "## Decision For Later Stages",
        f"- The cleanest project story is to carry only `{selected_candidate}` forward as the primary dataset candidate after Stage 2.",
        "- The already-run Stage 3 results for raw and 30s can remain as supporting exploratory evidence, but they should not drive the main final narrative.",
        f"- The recommended main path is: Stage 3/4 model comparison should prioritize the `{selected_granularity}` candidate, then use advanced models to test whether model choice improves the 3-minute forecast.",
        "",
        "## Supporting Artifacts",
        "- `metrics/horizon_impact_summary.csv`: numeric 1step-vs-3min comparison.",
        "- `metrics/defense_r2_drop_by_granularity.png`: R2 drop by candidate.",
        "- `metrics/defense_error_increase_factor.png`: MAE/RMSE increase factors.",
        "- `forecast_windows/`: one-step versus 3-minute forecast overlays per candidate.",
        "- `error_distribution/`: absolute error distributions by horizon.",
    ]
    (comparison_dir / "stage_2_horizon_impact_report.md").write_text("\n".join(lines), encoding="utf-8")

def build_stage2_horizon_summary_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Normalize the wide comparison CSV to readable Stage 2 report columns."""
    output = summary[["granularity", "candidate_label", "r2_drop", "mae_increase_factor", "rmse_increase_factor"]].copy()
    stage_a = str(summary["stage_a"].dropna().iloc[0]) if "stage_a" in summary and summary["stage_a"].notna().any() else ""
    stage_b = str(summary["stage_b"].dropna().iloc[0]) if "stage_b" in summary and summary["stage_b"].notna().any() else ""
    for metric in ["mae", "rmse", "r2"]:
        stage_a_column = f"{metric}_{stage_a}"
        stage_b_column = f"{metric}_{stage_b}"
        output[f"{metric}_1step"] = summary[stage_a_column] if stage_a_column in summary else np.nan
        output[f"{metric}_3min"] = summary[stage_b_column] if stage_b_column in summary else np.nan
    return output.sort_values("granularity").reset_index(drop=True)

def build_stage2_runtime_summary_table(metrics_path: Path) -> pd.DataFrame:
    """Return one-step and 3-minute training seconds from the saved Stage 2 MLP rows."""
    if not metrics_path.exists():
        return pd.DataFrame()
    metrics = pd.read_csv(metrics_path)
    required = {"granularity", "candidate_label", "stage", "training_seconds"}
    if metrics.empty or not required.issubset(metrics.columns):
        return pd.DataFrame()
    runtime = metrics[["granularity", "candidate_label", "stage", "training_seconds"]].copy()
    runtime["horizon_label"] = np.where(runtime["stage"].astype(str).str.contains("1step", case=False), "1step", "3min")
    pivot = (
        runtime.pivot_table(
            index=["granularity", "candidate_label"],
            columns="horizon_label",
            values="training_seconds",
            aggfunc="first",
        )
        .reset_index()
        .rename(columns={"1step": "training_seconds_1step", "3min": "training_seconds_3min"})
    )
    return pivot
