"""Run the configured forecasting stages and write their diagnostics."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .arimax import run_arimax_forecasts, run_univariate_arima_forecasts
from .ets import run_univariate_exponential_smoothing_forecasts
from .helpers import build_univariate_preparation_candidates

from ..plots import (
    write_stage3_arima_review,
    write_stage3_exponential_smoothing_review,
    write_univariate_comparison_plots,
)
from ..plots.stage_1_screening import write_univariate_neural_diagnostics


def run_univariate_analysis(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    forecasting_policy: dict[str, Any],
    analysis_policy: dict[str, Any],
    output_dir: Path,
    reports_dir: Path,
    plots_dir: Path,
    derived_data_dir: Path,
    timestamp_column: str,
) -> dict[str, pd.DataFrame]:
    """Run the configured univariate model families."""
    from .lstm import run_lstm_test_comparison
    from .mlp import run_mlp_test_comparison

    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    derived_data_dir.mkdir(parents=True, exist_ok=True)

    protocol = forecasting_policy["experimental_protocol"]
    target_granularities = list(protocol["target_granularities"])
    forecast_output_scale = str(analysis_policy.get("forecast_output_scale", "original"))

    arima_config = analysis_policy.get("arima", {})
    if bool(arima_config.get("enabled", False)):
        print("[Univariate] Starting ARIMA grid.", flush=True)
        arima_results = run_univariate_arima_forecasts(
            datasets=datasets,
            target_column=target_column,
            target_granularities=target_granularities,
            granularity_options=granularity_options,
            resampling_policy=resampling_policy,
            forecasting_policy=forecasting_policy,
            protocol=protocol,
            output_dir=output_dir,
            reports_dir=reports_dir,
            plots_dir=plots_dir,
            timestamp_column=timestamp_column,
        )
        print(f"[Univariate] Finished ARIMA grid: {len(arima_results['arima_metrics'])} metric rows.", flush=True)
    else:
        arima_results = {
            "arima_forecasts": pd.DataFrame(columns=["ds", "y", "forecast", "granularity"]),
            "arima_metrics": pd.DataFrame(columns=["granularity", "model", "mae", "rmse", "r2"]),
        }

    ets_config = analysis_policy.get("exponential_smoothing", {})
    if bool(ets_config.get("enabled", False)):
        print("[Univariate] Starting exponential-smoothing grid.", flush=True)
        ets_results = run_univariate_exponential_smoothing_forecasts(
            datasets=datasets,
            target_column=target_column,
            target_granularities=target_granularities,
            granularity_options=granularity_options,
            resampling_policy=resampling_policy,
            forecasting_policy=forecasting_policy,
            protocol=protocol,
            output_dir=output_dir,
            timestamp_column=timestamp_column,
        )
        print(f"[Univariate] Finished exponential-smoothing grid: {len(ets_results['exponential_smoothing_metrics'])} metric rows.", flush=True)
    else:
        ets_results = {
            "exponential_smoothing_forecasts": pd.DataFrame(columns=["ds", "y", "forecast", "granularity"]),
            "exponential_smoothing_metrics": pd.DataFrame(columns=["granularity", "candidate_label", "model", "mae", "rmse", "r2"]),
            "exponential_smoothing_parameters": pd.DataFrame(),
            "exponential_smoothing_top3_parameters": pd.DataFrame(),
        }

    print("[Univariate] Preparing neural candidate windows.", flush=True)
    candidate_specs, scaling_summary, mlp_window_summary = build_univariate_preparation_candidates(
        datasets=datasets,
        target_column=target_column,
        target_granularities=target_granularities,
        granularity_options=granularity_options,
        resampling_policy=resampling_policy,
        protocol=protocol,
        timestamp_column=timestamp_column,
    )
    print(f"[Univariate] Prepared {len(candidate_specs)} neural candidate grids.", flush=True)

    write_full_forecasts = bool(forecasting_policy.get("write_full_forecasts", False))

    print("[Univariate] Starting MLP grid.", flush=True)
    analysis_policy.setdefault("mlp", {}).setdefault("forecast_output_scale", forecast_output_scale)
    mlp_results = run_mlp_test_comparison(
        candidate_specs, scaling_summary, analysis_policy, write_full_forecasts, output_dir,
    )
    print(f"[Univariate] Finished MLP grid: {len(mlp_results['mlp_test_comparison'])} scored fits.", flush=True)

    print("[Univariate] Starting LSTM grid.", flush=True)
    analysis_policy.setdefault("lstm", {}).setdefault("forecast_output_scale", forecast_output_scale)
    lstm_results = run_lstm_test_comparison(candidate_specs, analysis_policy, write_full_forecasts, output_dir)
    print(f"[Univariate] Finished LSTM grid: {len(lstm_results['lstm_test_comparison'])} scored fits.", flush=True)

    print("[Univariate] Writing univariate plots.", flush=True)
    write_univariate_neural_diagnostics(mlp_results, lstm_results, plots_dir)
    write_univariate_comparison_plots(
        arima_metrics=arima_results["arima_metrics"],
        mlp_test_comparison=mlp_results["mlp_test_comparison"],
        arima_forecasts=arima_results["arima_forecasts"],
        mlp_forecasts=mlp_results["mlp_forecasts"],
        output_dir=plots_dir,
        exponential_smoothing_metrics=ets_results["exponential_smoothing_metrics"],
        exponential_smoothing_forecasts=ets_results["exponential_smoothing_forecasts"],
        lstm_test_comparison=lstm_results["lstm_test_comparison"],
        lstm_forecasts=lstm_results["lstm_forecasts"],
    )
    if not arima_results["arima_metrics"].empty:
        write_stage3_arima_review(output_dir.parent, plots_dir)
    if not ets_results["exponential_smoothing_metrics"].empty:
        write_stage3_exponential_smoothing_review(output_dir.parent, plots_dir)
    print("[Univariate] Finished univariate analysis.", flush=True)
    return {
        **arima_results,
        **ets_results,
        "scaling_summary": scaling_summary,
        "mlp_window_summary": mlp_window_summary,
        **mlp_results,
        **lstm_results,
    }


def run_multivariate_analysis(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    forecasting_policy: dict[str, Any],
    analysis_policy: dict[str, Any],
    output_dir: Path,
    reports_dir: Path,
    plots_dir: Path,
    derived_data_dir: Path,
    timestamp_column: str,
) -> dict[str, pd.DataFrame]:
    """Run the configured Stage 4 multivariate model family."""
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    model_family = str(analysis_policy.get("model_family", "arimax")).lower()
    lstm_config = analysis_policy.get("lstm", {})
    if model_family == "lstm" and bool(lstm_config.get("enabled", False)):
        from .lstm import run_multivariate_lstm_forecasts

        return run_multivariate_lstm_forecasts(
            datasets=datasets,
            target_column=target_column,
            granularity_options=granularity_options,
            resampling_policy=resampling_policy,
            forecasting_policy=forecasting_policy,
            analysis_policy=analysis_policy,
            output_dir=output_dir,
            plots_dir=plots_dir,
            derived_data_dir=derived_data_dir,
            timestamp_column=timestamp_column,
        )

    return run_arimax_forecasts(
        datasets=datasets,
        target_column=target_column,
        target_granularities=analysis_policy.get("target_granularities", ["1min"]),
        granularity_options=granularity_options,
        resampling_policy=resampling_policy,
        forecasting_policy=forecasting_policy,
        analysis_policy=analysis_policy,
        output_dir=output_dir,
        reports_dir=reports_dir,
        plots_dir=plots_dir,
        derived_data_dir=derived_data_dir,
        timestamp_column=timestamp_column,
    )
