"""Stage 2 horizon-impact comparison plots from archived runs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .helpers import _safe_filename, _save_figure, first_forecast_output_scale

from ..reports.helpers import best_metric_rows
from ..reports.stage_2_horizon_impact import write_stage2_horizon_impact_report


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
    # Restrict the comparison to shared candidates when both archives contain them.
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
    return best_metric_rows(frame, ["stage", "granularity", "candidate_label"], "r2")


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
    # This command expects the one-step archive first and the three-minute archive second.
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
    # Match the plotted forecasts to the selected metric rows using the keys present in the archive.
    selected = forecasts.merge(metrics[metric_keys].drop_duplicates(), on=metric_keys, how="inner")
    if selected.empty:
        selected = forecasts[forecasts["candidate_label"].isin(metrics["candidate_label"].unique())].copy()

    for (granularity, candidate_label), frame in selected.groupby(["granularity", "candidate_label"]):
        plot_frame = frame.sort_values("ds").groupby("stage", group_keys=False).head(300)
        if plot_frame.empty or plot_frame["stage"].nunique() < 2:
            continue
        output_scale = first_forecast_output_scale(plot_frame)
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
    if forecasts.empty:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    selected = forecasts.copy()
    if "absolute_error" not in selected.columns:
        if {"y", "forecast"}.issubset(selected.columns):
            selected["absolute_error"] = (selected["y"] - selected["forecast"]).abs()
        else:
            return

    if "stage" not in selected.columns or "granularity" not in selected.columns:
        return

    selected = selected.dropna(subset=["absolute_error", "stage", "granularity"])
    if selected.empty:
        return

    fig, axis = plt.subplots(figsize=(11, 5))
    sns.boxplot(
        data=selected,
        x="granularity",
        y="absolute_error",
        hue="stage",
        showfliers=False,
        ax=axis,
    )

    output_scale = first_forecast_output_scale(selected)
    axis.set_title("Absolute Forecast Error Distribution By Horizon")
    axis.set_xlabel("Granularity")
    axis.set_ylabel(f"Absolute error ({output_scale})")
    axis.legend(loc="best", fontsize=8, title="Horizon")

    _save_figure(fig, output_dir / "defense_absolute_error_distribution.png")
