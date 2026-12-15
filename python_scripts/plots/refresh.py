"""Regenerate forecasting plots from artifacts already on disk."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..forecasting.artifacts import log_step, read_arimax_baseline
from ..reports import write_stage4_multivariate_model_comparison
from . import (
    build_arimax_top_models,
    write_mlp_training_diagnostic_plots,
    write_stage3_arima_review,
    write_stage3_exponential_smoothing_review,
    write_stage3_univariate_r2_review,
    write_stage4_arimax_plots,
    write_target_correlation_barplots,
    write_test_comparison_metric_plots,
)
from .helpers import read_optional_csv
from .stage_2_horizon_impact import (
    _write_archived_stage_error_distribution,
    _write_archived_stage_metric_comparisons,
)


def refresh_current_stage_plots(
    current_output: Path,
    stage_output: Path,
    forecasting_config: dict[str, Any],
    forecasting_plots_output: Path,
    stage2_compare_plots: bool = False,
) -> None:
    stage_name = str(forecasting_config.get("active_stage", "")).strip()

    # The resolved Stage 0 path takes priority over the configured forecasting stage.
    if stage_output.name == "stage_0_preprocessing":
        refresh_stage0_preprocessing_plots(current_output)
        return
    if stage2_compare_plots:
        refresh_stage2_horizon_comparison_plots(current_output)
        return
    if not stage_name:
        refresh_stage0_preprocessing_plots(current_output)
        return

    if stage_name in {
        "stage_1_mlp_screening_1step",
        "stage_2_baseline_1step_top3",
        "stage_2_baseline_3min_top3",
        "stage_3_univariate_mlp_3min",
        "stage_3_univariate_lstm_3min",
        "stage_4_multivariate_lstm_3min",
    }:
        refresh_neural_stage_plots(stage_output, forecasting_plots_output)
        return

    if stage_name == "stage_3_univariate_arima_3min":
        write_stage3_arima_review(stage_output)
        return

    if stage_name == "stage_3_univariate_exponential_smoothing_3min":
        write_stage3_exponential_smoothing_review(stage_output)
        return

    if stage_name == "stage_4_arimax_3min":
        refresh_stage4_arimax_plots(
            stage_output=stage_output,
            forecasting_plots_output=forecasting_plots_output,
            configured_baseline=forecasting_config.get("multivariate", {}).get("baseline", {}),
        )
        return

    if stage_name == "stage_3_univariate_model_comparison":
        write_stage3_univariate_r2_review(current_output / "stage_3_advanced_models")
        return

    if stage_name == "stage_4_multivariate_model_comparison":
        arimax_stage = forecasting_config["stages"]["stage_4_arimax_3min"]
        configured_baseline = arimax_stage["multivariate_settings"].get("baseline", {})
        baseline = read_arimax_baseline(stage_output.parent / "arimax" / "forecasting", configured_baseline)
        write_stage4_multivariate_model_comparison(stage_output.parent, baseline, output_dir=stage_output)
        return

    raise ValueError(
        f"Plot-only refresh is not configured for forecasting stage '{stage_name}'. "
        "Add a refresh branch in refresh_current_stage_plots()."
    )


def refresh_stage0_preprocessing_plots(current_output: Path) -> None:
    stage0_output = current_output / "stage_0_preprocessing"
    tables_root = stage0_output / "tables" / "pre_forecasting_summary"
    plots_root = stage0_output / "plots"

    correlation_path = tables_root / "target_correlations.csv"
    if not correlation_path.is_file():
        raise FileNotFoundError(f"Run Stage 0 preprocessing before refreshing plots. Missing: {correlation_path}")
    correlation_summary = pd.read_csv(correlation_path)
    if correlation_summary.empty:
        raise ValueError(f"No correlations to plot in {correlation_path}")
    write_target_correlation_barplots(
        correlation_summary,
        plots_root / "pre_forecasting" / "target_correlations",
    )

    log_step(
        "Stage 0 plot-only refresh regenerated plots that can be rebuilt directly "
        "from existing summary tables. Full Stage 0 diagnostic plots still require "
        "the preprocessing dataframes and should be regenerated with the normal "
        "'Stage 0 - Preprocessing' task."
    )


def refresh_neural_stage_plots(stage_output: Path, forecasting_plots_output: Path) -> None:
    """Reuse the metric and loss files written by either MLP or LSTM."""
    summary_dir = stage_output / "tables" / "forecasting_summary"

    # Neural stages use different filenames. Check the stage summary tables before raw model outputs.
    test_comparison = first_existing_csv(
        [
            summary_dir / "univariate_mlp_test_comparison.csv",
            summary_dir / "univariate_lstm_test_comparison.csv",
            summary_dir / "multivariate_lstm_metrics.csv",
            stage_output / "forecasting" / "multivariate_lstm_metrics.csv",
        ]
    )

    if not test_comparison.empty:
        write_test_comparison_metric_plots(test_comparison, forecasting_plots_output)

    training_history = first_existing_csv(
        [
            stage_output / "forecasting" / "mlp_training_history.csv",
            stage_output / "forecasting" / "lstm_training_history.csv",
            stage_output / "forecasting" / "multivariate_lstm_training_history.csv",
            summary_dir / "univariate_mlp_training_history.csv",
            summary_dir / "univariate_lstm_training_history.csv",
        ]
    )

    if not training_history.empty:
        write_mlp_training_diagnostic_plots(training_history, test_comparison, forecasting_plots_output / "training")

    if test_comparison.empty and training_history.empty:
        raise FileNotFoundError(
            f"No reusable MLP/LSTM plot inputs were found under '{stage_output}'. "
            "Expected test-comparison metrics or training-history CSV files."
        )


def refresh_stage2_horizon_comparison_plots(current_output: Path) -> None:
    # The archive comparison task saved these inputs. This path redraws the supported panels from them.
    comparison_dir = current_output / "stage_2_horizon_impact" / "comparison"
    metrics_path = comparison_dir / "metrics" / "stage_mlp_candidate_metrics.csv"
    forecasts_path = comparison_dir / "forecast_windows" / "stage_mlp_candidate_forecasts.csv"

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 2 comparison metrics: {metrics_path}. "
            "Run the Stage 2 comparison task once before using plot-only refresh."
        )

    metrics = pd.read_csv(metrics_path)
    forecasts = first_existing_csv([forecasts_path])


    _write_archived_stage_metric_comparisons(metrics, comparison_dir / "metrics")

    if not forecasts.empty:
        _write_archived_stage_error_distribution(
            forecasts,
            metrics,
            comparison_dir / "error_distribution",
        )


def refresh_stage4_arimax_plots(
    stage_output: Path,
    forecasting_plots_output: Path,
    configured_baseline: dict[str, Any],
) -> None:
    metrics_path = stage_output / "forecasting" / "arimax_metrics.csv"
    forecasts_path = stage_output / "forecasting" / "arimax_forecasts.csv"

    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing ARIMAX metrics file: {metrics_path}")

    metrics = pd.read_csv(metrics_path)
    forecasts = first_existing_csv([forecasts_path])

    baseline = read_arimax_baseline(metrics_path.parent, configured_baseline)
    top_models = build_arimax_top_models(metrics)

    write_stage4_arimax_plots(
        metrics=metrics,
        forecasts=forecasts,
        top_models=top_models,
        baseline=baseline,
        output_dir=forecasting_plots_output,
    )


def first_existing_csv(paths: list[Path]) -> pd.DataFrame:
    # Respect the caller's precedence even when the first existing CSV contains only its header.
    for path in paths:
        if path.exists():
            return read_optional_csv(path)
    return pd.DataFrame()
