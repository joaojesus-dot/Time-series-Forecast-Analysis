from __future__ import annotations

import warnings
from queue import Empty
from multiprocessing import get_context
from multiprocessing.queues import Queue
from datetime import timedelta
from pathlib import Path
from time import perf_counter
from typing import Any, TypedDict, cast

import numpy as np
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.models import LSTM as NeuralForecastLSTM
from neuralforecast.models import MLP as NeuralForecastMLP
from scipy.optimize import minimize_scalar
from statsforecast import StatsForecast
from statsforecast.models import ARIMA, AutoETS, Holt, SimpleExponentialSmoothingOptimized

try:
    from exploration import build_forecast_metric_row, forecast_metrics
    from plots import (
        write_mlp_training_diagnostic_plots,
        write_stage3_arima_review,
        write_stage3_exponential_smoothing_review,
        write_test_comparison_metric_plots,
        write_test_comparison_plots,
        write_univariate_comparison_plots,
    )
    from preprocessing import (
        Scaler,
        apply_linear_scaler,
        build_forecasting_frame,
        change_granularity,
        fit_linear_scaler,
        split_train_test,
        statsforecast_frequency,
        steps_for_duration,
    )
except ImportError:  # pragma: no cover - package import path
    from .exploration import build_forecast_metric_row, forecast_metrics
    from .plots import (
        write_mlp_training_diagnostic_plots,
        write_stage3_arima_review,
        write_stage3_exponential_smoothing_review,
        write_test_comparison_metric_plots,
        write_test_comparison_plots,
        write_univariate_comparison_plots,
    )
    from .preprocessing import (
        Scaler,
        apply_linear_scaler,
        build_forecasting_frame,
        change_granularity,
        fit_linear_scaler,
        split_train_test,
        statsforecast_frequency,
        steps_for_duration,
    )


class WindowBundle(TypedDict):
    x: pd.DataFrame
    y_model: pd.Series
    target_dates: pd.Series
    y_actual: pd.Series
    prev_y_1: pd.Series
    prev_y_2: pd.Series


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
    """Run ARIMA and MLP evaluations for the configured univariate datasets."""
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
        print(
            f"[Univariate] Finished ARIMA grid: {len(arima_results['arima_metrics'])} scored fits.",
            flush=True,
        )
    else:
        arima_results = {
            "arima_forecasts": pd.DataFrame(columns=["ds", "y", "forecast", "granularity"]),
            "arima_metrics": pd.DataFrame(columns=["granularity", "model", "mae", "rmse", "r2"]),
        }

    exponential_smoothing_config = analysis_policy.get("exponential_smoothing", {})
    if bool(exponential_smoothing_config.get("enabled", False)):
        print("[Univariate] Starting exponential-smoothing grid.", flush=True)
        exponential_smoothing_results = run_univariate_exponential_smoothing_forecasts(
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
        print(
            "[Univariate] Finished exponential-smoothing grid: "
            f"{len(exponential_smoothing_results['exponential_smoothing_metrics'])} scored fits.",
            flush=True,
        )
    else:
        exponential_smoothing_results = {
            "exponential_smoothing_forecasts": pd.DataFrame(columns=["ds", "y", "forecast", "granularity"]),
            "exponential_smoothing_metrics": pd.DataFrame(
                columns=["granularity", "candidate_label", "model", "mae", "rmse", "r2"]
            ),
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

    print("[Univariate] Starting MLP grid.", flush=True)
    analysis_policy.setdefault("mlp", {}).setdefault("forecast_output_scale", forecast_output_scale)
    mlp_results = run_mlp_test_comparison(
        candidate_specs=candidate_specs,
        scaling_summary=scaling_summary,
        analysis_policy=analysis_policy,
        write_full_forecasts=bool(forecasting_policy.get("write_full_forecasts", False)),
        output_dir=output_dir,
    )
    print(
        f"[Univariate] Finished MLP grid: {len(mlp_results['mlp_test_comparison'])} scored fits.",
        flush=True,
    )

    print("[Univariate] Starting LSTM grid.", flush=True)
    analysis_policy.setdefault("lstm", {}).setdefault("forecast_output_scale", forecast_output_scale)
    lstm_results = run_lstm_test_comparison(
        candidate_specs=candidate_specs,
        analysis_policy=analysis_policy,
        write_full_forecasts=bool(forecasting_policy.get("write_full_forecasts", False)),
        output_dir=output_dir,
    )
    print(
        f"[Univariate] Finished LSTM grid: {len(lstm_results['lstm_test_comparison'])} scored fits.",
        flush=True,
    )

    print("[Univariate] Writing univariate plots.", flush=True)
    write_test_comparison_metric_plots(
        mlp_results["mlp_test_comparison"],
        plots_dir / "test_comparison_metrics",
    )
    write_test_comparison_plots(
        mlp_results["mlp_forecasts"],
        plots_dir / "test_comparison",
    )
    write_mlp_training_diagnostic_plots(
        mlp_results["mlp_training_history"],
        mlp_results["mlp_test_comparison"],
        plots_dir / "training_diagnostics",
    )
    write_test_comparison_metric_plots(
        lstm_results["lstm_test_comparison"],
        plots_dir / "lstm_test_comparison_metrics",
    )
    write_test_comparison_plots(
        lstm_results["lstm_forecasts"],
        plots_dir / "lstm_test_comparison",
    )
    write_mlp_training_diagnostic_plots(
        lstm_results["lstm_training_history"],
        lstm_results["lstm_test_comparison"],
        plots_dir / "lstm_training_diagnostics",
        model_label="LSTM",
    )
    write_univariate_comparison_plots(
        arima_metrics=arima_results["arima_metrics"],
        mlp_test_comparison=mlp_results["mlp_test_comparison"],
        arima_forecasts=arima_results["arima_forecasts"],
        mlp_forecasts=mlp_results["mlp_forecasts"],
        exponential_smoothing_metrics=exponential_smoothing_results["exponential_smoothing_metrics"],
        exponential_smoothing_forecasts=exponential_smoothing_results["exponential_smoothing_forecasts"],
        lstm_test_comparison=lstm_results["lstm_test_comparison"],
        lstm_forecasts=lstm_results["lstm_forecasts"],
        output_dir=plots_dir,
    )
    if not arima_results["arima_metrics"].empty:
        write_stage3_arima_review(output_dir.parent, plots_dir)
    if not exponential_smoothing_results["exponential_smoothing_metrics"].empty:
        write_stage3_exponential_smoothing_review(output_dir.parent, plots_dir)
    print("[Univariate] Finished univariate analysis.", flush=True)
    return {
        **arima_results,
        **exponential_smoothing_results,
        "scaling_summary": scaling_summary,
        "mlp_window_summary": mlp_window_summary,
        **mlp_results,
        **lstm_results,
    }


def run_univariate_arima_forecasts(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    target_granularities: list[str],
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    forecasting_policy: dict[str, Any],
    protocol: dict[str, Any],
    output_dir: Path,
    reports_dir: Path,
    plots_dir: Path,
    timestamp_column: str,
) -> dict[str, pd.DataFrame]:
    """Fit the configured ARIMA order grid on each univariate modeling granularity."""
    del reports_dir, plots_dir
    forecast_frames = []
    metric_rows = []
    arima_config = forecasting_policy.get("univariate", {}).get("arima", forecasting_policy.get("arima", {}))
    output_scale = str(forecasting_policy.get("univariate", {}).get("forecast_output_scale", "original"))
    write_full_forecasts = bool(forecasting_policy.get("write_full_forecasts", False))
    default_timeout_seconds = int(arima_config.get("timeout_seconds_per_fit", 300))
    if bool(arima_config.get("resume_existing_outputs", False)):
        existing_metrics = read_existing_csv_output(output_dir / "arima_metrics.csv")
        if not existing_metrics.empty:
            metric_rows.extend(existing_metrics.to_dict("records"))
        existing_forecasts = read_existing_csv_output(output_dir / "arima_forecasts.csv")
        if not existing_forecasts.empty:
            forecast_frames.append(existing_forecasts)
    candidate_specs, _scaling_summary, _window_summary = build_univariate_preparation_candidates(
        datasets=datasets,
        target_column=target_column,
        target_granularities=target_granularities,
        granularity_options=granularity_options,
        resampling_policy=resampling_policy,
        protocol=protocol,
        timestamp_column=timestamp_column,
    )
    candidate_specs = select_configured_candidate_specs(candidate_specs, arima_config)
    arima_planning_summary = build_arima_planning_summary(candidate_specs, arima_config)
    if not arima_planning_summary.empty:
        write_csv_output(arima_planning_summary, output_dir / "arima_planning_summary.csv")
    arima_plan = build_arima_candidate_fit_plan(candidate_specs, arima_config)
    evaluation_modes = arima_evaluation_modes(arima_config)
    total_models = len(arima_plan) * len(evaluation_modes)
    completed_models = 0
    persistence_baseline_candidates: set[str] = set()
    run_started = perf_counter()
    if total_models:
        timeout_overrides = arima_config.get("timeout_seconds_by_granularity", {})
        timeout_note = (
            ", ".join(
                f"{granularity}={format_duration(int(seconds))}"
                for granularity, seconds in sorted(timeout_overrides.items())
            )
            if isinstance(timeout_overrides, dict) and timeout_overrides
            else f"default={format_duration(default_timeout_seconds)}"
        )
        print(
            f"[ARIMA] Starting bounded selected-candidate grid: {total_models} model fits "
            f"timeouts/model=({timeout_note}).",
            flush=True,
        )

    for candidate, p_value, d_value, q_value, order_source in arima_plan:
        granularity = str(candidate["granularity"])
        id_key = f"{protocol['dataset_prefix']}_{granularity}"
        prepared_frame = cast(pd.DataFrame, candidate["prepared_frame"])
        train_frame, test_frame = build_candidate_train_test_frames(prepared_frame)
        model_alias = f"ARIMA_p{p_value}_d{d_value}_q{q_value}"
        candidate_label = str(candidate["candidate_label"])
        effective_difference_order = int(candidate["difference_order"]) + int(d_value)
        timeout_seconds = arima_timeout_seconds_for_granularity(arima_config, granularity, default_timeout_seconds)
        for evaluation_mode in evaluation_modes:
            print(
                f"[ARIMA] Fitting {completed_models + 1}/{total_models}: "
                f"candidate={candidate_label} order=({p_value},{d_value},{q_value}) "
                f"mode={evaluation_mode} effective_d={effective_difference_order} source={order_source} "
                f"train_rows={len(train_frame)} test_rows={len(test_frame)} timeout={format_duration(timeout_seconds)}",
                flush=True,
            )
            fit_started = perf_counter()
            try:
                if evaluation_mode == "rolling_horizon":
                    forecast_frame = forecast_arima_rolling_horizon_with_timeout(
                        prepared_frame=prepared_frame,
                        train_frame=train_frame,
                        test_frame=test_frame,
                        candidate=candidate,
                        frequency=str(candidate["frequency"]),
                        p_value=p_value,
                        d_value=d_value,
                        q_value=q_value,
                        model_alias=model_alias,
                        arima_config=arima_config,
                        output_scale=output_scale,
                        timeout_seconds=timeout_seconds,
                    )
                else:
                    forecast_frame = forecast_arima_with_timeout(
                        train_frame=train_frame,
                        test_frame=test_frame,
                        frequency=str(candidate["frequency"]),
                        p_value=p_value,
                        d_value=d_value,
                        q_value=q_value,
                        model_alias=model_alias,
                        arima_config=arima_config,
                        timeout_seconds=timeout_seconds,
                    )
                    forecast_frame = reconstruct_arima_candidate_forecast(
                        forecast_frame,
                        candidate=candidate,
                        output_scale=output_scale,
                    )
            except Exception as exc:  # pragma: no cover - defensive for long model grids
                completed_models += 1
                fit_seconds = perf_counter() - fit_started
                elapsed_seconds = perf_counter() - run_started
                average_seconds = elapsed_seconds / completed_models
                remaining_seconds = max(total_models - completed_models, 0) * average_seconds
                print(
                    f"[ARIMA] Failed {completed_models}/{total_models}: "
                    f"{model_alias} for {candidate_label} mode={evaluation_mode}: {type(exc).__name__}: {exc} | "
                    f"elapsed={format_duration(elapsed_seconds)} avg/model={format_duration(average_seconds)} "
                    f"ETA={format_duration(remaining_seconds)}",
                    flush=True,
                )
                metric_rows.append(
                    {
                        "granularity": granularity,
                        "candidate_label": candidate_label,
                        "model": model_alias,
                        "p": p_value,
                        "d": d_value,
                        "q": q_value,
                        "preprocessing_difference_order": int(candidate["difference_order"]),
                        "effective_difference_order": effective_difference_order,
                        "order_source": order_source,
                        "evaluation_mode": evaluation_mode,
                        "train_rows": len(train_frame),
                        "test_rows": len(test_frame),
                        "mae": np.nan,
                        "rmse": np.nan,
                        "mape": np.nan,
                        "smape": np.nan,
                        "bias": np.nan,
                        "r2": np.nan,
                        "fit_status": "failed",
                        "fit_seconds": fit_seconds,
                        "timeout_seconds": timeout_seconds,
                        "rolling_windows": 0,
                        "rolling_horizon_steps": 0,
                        "warning_count": 1,
                        "warnings": str(exc),
                        "forecast_output_scale": output_scale,
                    }
                )
                write_arima_partial_outputs(output_dir, metric_rows, forecast_frames, write_full_forecasts)
                continue
            forecast_frame = add_forecast_metadata(
                forecast_frame,
                id_key=id_key,
                granularity=granularity,
                model_alias=model_alias,
                p_value=p_value,
                d_value=d_value,
                q_value=q_value,
                train_rows=len(train_frame),
                test_rows=len(test_frame),
                candidate_label=candidate_label,
            )
            forecast_frame["preprocessing_difference_order"] = int(candidate["difference_order"])
            forecast_frame["effective_difference_order"] = effective_difference_order
            forecast_frame["order_source"] = order_source
            forecast_frame["evaluation_mode"] = evaluation_mode
            forecast_frame["forecast_output_scale"] = output_scale
            forecast_frames.append(forecast_frame)
            metric_row = build_forecast_metric_row(forecast_frame)
            metric_row["candidate_label"] = candidate_label
            metric_row["preprocessing_difference_order"] = int(candidate["difference_order"])
            metric_row["effective_difference_order"] = effective_difference_order
            metric_row["order_source"] = order_source
            metric_row["evaluation_mode"] = evaluation_mode
            metric_row["fit_status"] = "scored"
            metric_row["fit_seconds"] = perf_counter() - fit_started
            metric_row["timeout_seconds"] = timeout_seconds
            metric_row["rolling_windows"] = int(forecast_frame.attrs.get("rolling_windows", 0))
            metric_row["rolling_horizon_steps"] = int(forecast_frame.attrs.get("rolling_horizon_steps", 0))
            metric_row["warning_count"] = int(forecast_frame.attrs.get("warning_count", 0))
            metric_row["warnings"] = "; ".join(forecast_frame.attrs.get("warnings", []))
            metric_row["forecast_output_scale"] = output_scale
            metric_rows.append(metric_row)
            completed_models += 1
            elapsed_seconds = perf_counter() - run_started
            average_seconds = elapsed_seconds / completed_models
            remaining_seconds = max(total_models - completed_models, 0) * average_seconds
            print(
                f"[ARIMA] Finished {completed_models}/{total_models}: "
                f"{model_alias} mode={evaluation_mode} MAE={metric_row['mae']:.4f} RMSE={metric_row['rmse']:.4f} "
                f"R2={metric_row.get('r2', np.nan):.4f} | "
                f"elapsed={format_duration(elapsed_seconds)} avg/model={format_duration(average_seconds)} "
                f"ETA={format_duration(remaining_seconds)}",
                flush=True,
            )
            write_arima_partial_outputs(output_dir, metric_rows, forecast_frames, write_full_forecasts)
            if (
                bool(arima_config.get("include_persistence_baseline", False))
                and evaluation_mode == "rolling_horizon"
                and candidate_label not in persistence_baseline_candidates
            ):
                persistence_baseline_candidates.add(candidate_label)
                persistence_frame = build_rolling_persistence_baseline(
                    prepared_frame=prepared_frame,
                    candidate=candidate,
                    target_dates=forecast_frame["ds"],
                    output_scale=output_scale,
                    model_alias="Persistence_rolling_horizon",
                )
                persistence_frame = add_forecast_metadata(
                    persistence_frame,
                    id_key=id_key,
                    granularity=granularity,
                    model_alias="Persistence_rolling_horizon",
                    p_value=0,
                    d_value=0,
                    q_value=0,
                    train_rows=len(train_frame),
                    test_rows=len(persistence_frame),
                    candidate_label=candidate_label,
                )
                persistence_frame["preprocessing_difference_order"] = int(candidate["difference_order"])
                persistence_frame["effective_difference_order"] = int(candidate["difference_order"])
                persistence_frame["order_source"] = "rolling_persistence_baseline"
                persistence_frame["forecast_output_scale"] = output_scale
                persistence_frame["evaluation_mode"] = "rolling_horizon"
                forecast_frames.append(persistence_frame)
                persistence_metric = build_forecast_metric_row(persistence_frame)
                persistence_metric["candidate_label"] = candidate_label
                persistence_metric["preprocessing_difference_order"] = int(candidate["difference_order"])
                persistence_metric["effective_difference_order"] = int(candidate["difference_order"])
                persistence_metric["order_source"] = "rolling_persistence_baseline"
                persistence_metric["evaluation_mode"] = "rolling_horizon"
                persistence_metric["fit_status"] = "scored"
                persistence_metric["fit_seconds"] = 0.0
                persistence_metric["timeout_seconds"] = timeout_seconds
                persistence_metric["rolling_windows"] = len(persistence_frame)
                persistence_metric["rolling_horizon_steps"] = int(candidate["horizon_steps"])
                persistence_metric["warning_count"] = 0
                persistence_metric["warnings"] = ""
                persistence_metric["forecast_output_scale"] = output_scale
                metric_rows.append(persistence_metric)
                write_arima_partial_outputs(output_dir, metric_rows, forecast_frames, write_full_forecasts)

    if not metric_rows:
        return {
            "arima_forecasts": pd.DataFrame(columns=["ds", "y", "forecast"]),
            "arima_metrics": pd.DataFrame(columns=["granularity", "candidate_label", "model", "mae", "rmse", "r2"]),
        }

    forecasts = pd.concat(forecast_frames, ignore_index=True) if forecast_frames else pd.DataFrame()
    metrics = pd.DataFrame(metric_rows)
    sort_columns = [
        column
        for column in ["granularity", "candidate_label", "evaluation_mode", "d", "p", "q", "model"]
        if column in metrics.columns
    ]
    if sort_columns:
        metrics = metrics.sort_values(sort_columns).reset_index(drop=True)
    write_arima_partial_outputs(output_dir, metric_rows, forecast_frames, write_full_forecasts)
    print(
        f"[ARIMA] Completed fixed-order grid: {len(metrics)} scored fits "
        f"in {format_duration(perf_counter() - run_started)}.",
        flush=True,
    )
    return {"arima_forecasts": forecasts, "arima_metrics": metrics}


def run_univariate_exponential_smoothing_forecasts(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    target_granularities: list[str],
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    forecasting_policy: dict[str, Any],
    protocol: dict[str, Any],
    output_dir: Path,
    timestamp_column: str,
) -> dict[str, pd.DataFrame]:
    """Fit selected-candidate exponential-smoothing variants with rolling fixed-horizon forecasts."""
    forecast_frames = []
    metric_rows = []
    parameter_rows = []
    smoothing_config = forecasting_policy.get("univariate", {}).get("exponential_smoothing", {})
    output_scale = str(forecasting_policy.get("univariate", {}).get("forecast_output_scale", "original"))
    write_full_forecasts = bool(forecasting_policy.get("write_full_forecasts", False))
    candidate_specs, _scaling_summary, _window_summary = build_univariate_preparation_candidates(
        datasets=datasets,
        target_column=target_column,
        target_granularities=target_granularities,
        granularity_options=granularity_options,
        resampling_policy=resampling_policy,
        protocol=protocol,
        timestamp_column=timestamp_column,
    )
    candidate_specs = select_configured_candidate_specs(candidate_specs, smoothing_config)
    planning_summary = build_exponential_smoothing_planning_summary(candidate_specs, smoothing_config)
    if not planning_summary.empty:
        write_csv_output(planning_summary, output_dir / "exponential_smoothing_planning_summary.csv")

    fit_plan = build_exponential_smoothing_candidate_fit_plan(candidate_specs, smoothing_config)
    total_models = len(fit_plan)
    completed_models = 0
    persistence_baseline_candidates: set[str] = set()
    run_started = perf_counter()
    if total_models:
        print(
            f"[ETS] Starting selected-candidate rolling grid: {total_models} model fits.",
            flush=True,
        )

    for candidate, variant in fit_plan:
        granularity = str(candidate["granularity"])
        id_key = f"{protocol['dataset_prefix']}_{granularity}"
        prepared_frame = cast(pd.DataFrame, candidate["prepared_frame"])
        train_frame, test_frame = build_candidate_train_test_frames(prepared_frame)
        candidate_label = str(candidate["candidate_label"])
        model_alias = str(variant["name"])
        print(
            f"[ETS] Fitting {completed_models + 1}/{total_models}: "
            f"candidate={candidate_label} model={model_alias} "
            f"train_rows={len(train_frame)} test_rows={len(test_frame)}",
            flush=True,
        )
        fit_started = perf_counter()
        try:
            forecast_frame, parameter_row = forecast_exponential_smoothing_rolling_horizon(
                prepared_frame=prepared_frame,
                train_frame=train_frame,
                test_frame=test_frame,
                candidate=candidate,
                variant=variant,
                smoothing_config=smoothing_config,
                output_scale=output_scale,
            )
        except Exception as exc:  # pragma: no cover - defensive for optional model family
            completed_models += 1
            fit_seconds = perf_counter() - fit_started
            elapsed_seconds = perf_counter() - run_started
            average_seconds = elapsed_seconds / completed_models
            remaining_seconds = max(total_models - completed_models, 0) * average_seconds
            print(
                f"[ETS] Failed {completed_models}/{total_models}: "
                f"{model_alias} for {candidate_label}: {type(exc).__name__}: {exc} | "
                f"elapsed={format_duration(elapsed_seconds)} avg/model={format_duration(average_seconds)} "
                f"ETA={format_duration(remaining_seconds)}",
                flush=True,
            )
            metric_rows.append(
                {
                    "id_key": id_key,
                    "granularity": granularity,
                    "candidate_label": candidate_label,
                    "model": model_alias,
                    "smoothing_model_family": str(variant["family"]),
                    "evaluation_mode": "rolling_horizon",
                    "parameter_source": str(variant["parameter_source"]),
                    "alpha": variant.get("alpha"),
                    "beta": variant.get("beta"),
                    "gamma": np.nan,
                    "phi": np.nan,
                    "train_rows": len(train_frame),
                    "test_rows": len(test_frame),
                    "mae": np.nan,
                    "rmse": np.nan,
                    "mape": np.nan,
                    "smape": np.nan,
                    "bias": np.nan,
                    "r2": np.nan,
                    "fit_status": "failed",
                    "fit_seconds": fit_seconds,
                    "rolling_windows": 0,
                    "rolling_horizon_steps": int(candidate["horizon_steps"]),
                    "warning_count": 1,
                    "warnings": str(exc),
                    "forecast_output_scale": output_scale,
                }
            )
            write_exponential_smoothing_partial_outputs(
                output_dir,
                metric_rows,
                forecast_frames,
                parameter_rows,
                write_full_forecasts,
            )
            continue

        forecast_frame["id_key"] = id_key
        forecast_frame["granularity"] = granularity
        forecast_frame["model"] = model_alias
        forecast_frame["candidate_label"] = candidate_label
        forecast_frame["smoothing_model_family"] = str(variant["family"])
        forecast_frame["evaluation_mode"] = "rolling_horizon"
        forecast_frame["parameter_source"] = str(variant["parameter_source"])
        forecast_frame["alpha"] = parameter_row.get("alpha")
        forecast_frame["beta"] = parameter_row.get("beta")
        forecast_frame["gamma"] = parameter_row.get("gamma")
        forecast_frame["phi"] = parameter_row.get("phi")
        forecast_frame["train_rows"] = len(train_frame)
        forecast_frame["test_rows"] = len(test_frame)
        forecast_frame["forecast_output_scale"] = output_scale
        forecast_frames.append(forecast_frame)

        metric_row = build_generic_forecast_metric_row(forecast_frame)
        metric_row["smoothing_model_family"] = str(variant["family"])
        metric_row["evaluation_mode"] = "rolling_horizon"
        metric_row["parameter_source"] = str(variant["parameter_source"])
        metric_row["alpha"] = parameter_row.get("alpha")
        metric_row["beta"] = parameter_row.get("beta")
        metric_row["gamma"] = parameter_row.get("gamma")
        metric_row["phi"] = parameter_row.get("phi")
        metric_row["fit_status"] = "scored"
        metric_row["fit_seconds"] = perf_counter() - fit_started
        metric_row["rolling_windows"] = int(forecast_frame.attrs.get("rolling_windows", 0))
        metric_row["rolling_horizon_steps"] = int(forecast_frame.attrs.get("rolling_horizon_steps", 0))
        metric_row["warning_count"] = int(forecast_frame.attrs.get("warning_count", 0))
        metric_row["warnings"] = "; ".join(forecast_frame.attrs.get("warnings", []))
        metric_row["forecast_output_scale"] = output_scale
        metric_rows.append(metric_row)
        parameter_row.update(
            {
                "id_key": id_key,
                "granularity": granularity,
                "candidate_label": candidate_label,
                "model": model_alias,
                "smoothing_model_family": str(variant["family"]),
                "evaluation_mode": "rolling_horizon",
                "parameter_source": str(variant["parameter_source"]),
                "rolling_windows": int(forecast_frame.attrs.get("rolling_windows", 0)),
                "rolling_horizon_steps": int(forecast_frame.attrs.get("rolling_horizon_steps", 0)),
            }
        )
        parameter_rows.append(parameter_row)

        completed_models += 1
        elapsed_seconds = perf_counter() - run_started
        average_seconds = elapsed_seconds / completed_models
        remaining_seconds = max(total_models - completed_models, 0) * average_seconds
        print(
            f"[ETS] Finished {completed_models}/{total_models}: "
            f"{model_alias} MAE={metric_row['mae']:.4f} RMSE={metric_row['rmse']:.4f} "
            f"R2={metric_row.get('r2', np.nan):.4f} | "
            f"elapsed={format_duration(elapsed_seconds)} avg/model={format_duration(average_seconds)} "
            f"ETA={format_duration(remaining_seconds)}",
            flush=True,
        )
        write_exponential_smoothing_partial_outputs(
            output_dir,
            metric_rows,
            forecast_frames,
            parameter_rows,
            write_full_forecasts,
        )
        if bool(smoothing_config.get("include_persistence_baseline", False)) and candidate_label not in persistence_baseline_candidates:
            persistence_baseline_candidates.add(candidate_label)
            persistence_frame = build_rolling_persistence_baseline(
                prepared_frame=prepared_frame,
                candidate=candidate,
                target_dates=forecast_frame["ds"],
                output_scale=output_scale,
                model_alias="Persistence_rolling_horizon",
            )
            persistence_frame["id_key"] = id_key
            persistence_frame["granularity"] = granularity
            persistence_frame["model"] = "Persistence_rolling_horizon"
            persistence_frame["candidate_label"] = candidate_label
            persistence_frame["smoothing_model_family"] = "persistence"
            persistence_frame["evaluation_mode"] = "rolling_horizon"
            persistence_frame["parameter_source"] = "persistence_baseline"
            persistence_frame["alpha"] = np.nan
            persistence_frame["beta"] = np.nan
            persistence_frame["gamma"] = np.nan
            persistence_frame["phi"] = np.nan
            persistence_frame["train_rows"] = len(train_frame)
            persistence_frame["test_rows"] = len(persistence_frame)
            persistence_frame["forecast_output_scale"] = output_scale
            forecast_frames.append(persistence_frame)
            persistence_metric = build_generic_forecast_metric_row(persistence_frame)
            persistence_metric["smoothing_model_family"] = "persistence"
            persistence_metric["evaluation_mode"] = "rolling_horizon"
            persistence_metric["parameter_source"] = "persistence_baseline"
            persistence_metric["alpha"] = np.nan
            persistence_metric["beta"] = np.nan
            persistence_metric["gamma"] = np.nan
            persistence_metric["phi"] = np.nan
            persistence_metric["fit_status"] = "scored"
            persistence_metric["fit_seconds"] = 0.0
            persistence_metric["rolling_windows"] = len(persistence_frame)
            persistence_metric["rolling_horizon_steps"] = int(candidate["horizon_steps"])
            persistence_metric["warning_count"] = 0
            persistence_metric["warnings"] = ""
            persistence_metric["forecast_output_scale"] = output_scale
            metric_rows.append(persistence_metric)
            write_exponential_smoothing_partial_outputs(
                output_dir,
                metric_rows,
                forecast_frames,
                parameter_rows,
                write_full_forecasts,
            )

    if not metric_rows:
        return {
            "exponential_smoothing_forecasts": pd.DataFrame(columns=["ds", "y", "forecast"]),
            "exponential_smoothing_metrics": pd.DataFrame(
                columns=["granularity", "candidate_label", "model", "mae", "rmse", "r2"]
            ),
            "exponential_smoothing_parameters": pd.DataFrame(),
            "exponential_smoothing_top3_parameters": pd.DataFrame(),
        }

    forecasts = pd.concat(forecast_frames, ignore_index=True) if forecast_frames else pd.DataFrame()
    metrics = pd.DataFrame(metric_rows).sort_values(["granularity", "candidate_label", "model"]).reset_index(drop=True)
    parameters = pd.DataFrame(parameter_rows)
    top3 = build_exponential_smoothing_top3_parameters(metrics)
    write_exponential_smoothing_partial_outputs(
        output_dir,
        metric_rows,
        forecast_frames,
        parameter_rows,
        write_full_forecasts,
    )
    if not top3.empty:
        write_csv_output(top3, output_dir / "exponential_smoothing_top3_parameters.csv")
    print(
        f"[ETS] Completed exponential-smoothing grid: {len(metrics)} scored fits "
        f"in {format_duration(perf_counter() - run_started)}.",
        flush=True,
    )
    return {
        "exponential_smoothing_forecasts": forecasts,
        "exponential_smoothing_metrics": metrics,
        "exponential_smoothing_parameters": parameters,
        "exponential_smoothing_top3_parameters": top3,
    }


def build_univariate_preparation_candidates(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    target_granularities: list[str],
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    protocol: dict[str, Any],
    timestamp_column: str,
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    """Build shared univariate preprocessing candidates and MLP window counts."""
    candidate_specs: list[dict[str, Any]] = []
    scaling_summaries = []
    window_rows = []

    splits = protocol["splits"]
    train_fraction = float(splits["train"])
    horizon_duration = str(protocol["forecast_horizon"])
    lookback_duration = str(protocol["lookback_window"])
    difference_orders = list(protocol.get("differentiation_orders", [0, 1, 2]))
    scaling_method = str(protocol.get("scaling", {}).get("method", "standard"))

    raw_id_key = f"{protocol['dataset_prefix']}_raw"
    if raw_id_key not in datasets:
        return [], pd.DataFrame(), pd.DataFrame()

    raw_frame = build_forecasting_frame(datasets[raw_id_key], raw_id_key, target_column, timestamp_column)
    raw_train_frame, raw_test_frame = split_train_test(raw_frame, train_fraction)
    scaler = fit_linear_scaler(raw_train_frame["y"], scaling_method)
    raw_train_frame = add_scaled_target(raw_train_frame, scaler)
    raw_test_frame = add_scaled_target(raw_test_frame, scaler)

    for granularity in target_granularities:
        id_key = f"{protocol['dataset_prefix']}_{granularity}"
        frequency = statsforecast_frequency(granularity, granularity_options, resampling_policy)
        lookback_steps = steps_for_duration(lookback_duration, frequency)
        horizon_steps = steps_for_duration(horizon_duration, frequency)
        split_frame = build_split_first_granularity_frame(
            raw_train_frame=raw_train_frame,
            raw_test_frame=raw_test_frame,
            id_key=id_key,
            granularity=granularity,
            target_column=target_column,
            timestamp_column=timestamp_column,
            granularity_options=granularity_options,
            resampling_policy=resampling_policy,
        )

        for difference_order in difference_orders:
            transformed_frame = build_transformed_mlp_frame(split_frame, difference_order)
            for smoothing_window in smoothing_windows_for_granularity(protocol, granularity):
                if smoothing_window != "none":
                    try:
                        steps_for_duration(smoothing_window, frequency)
                    except ValueError:
                        continue
                prepared_frame = apply_train_only_smoothing(transformed_frame, smoothing_window, frequency)
                scaling_summary = build_pre_aggregation_scaling_summary(
                    prepared_frame,
                    scaler,
                    granularity,
                    target_column,
                    frequency,
                    scaling_method,
                    difference_order,
                    smoothing_window,
                )
                scaling_summaries.append(scaling_summary)
                scaler_row = scaling_summary.iloc[0].to_dict()
                candidate_label = build_candidate_label(granularity, difference_order, smoothing_window)
                train_windows = build_prepared_windows(prepared_frame, "train", lookback_steps, horizon_steps)
                test_windows = build_prepared_windows(prepared_frame, "test", lookback_steps, horizon_steps)
                candidate_specs.append(
                    {
                        "candidate_label": candidate_label,
                        "granularity": granularity,
                        "frequency": frequency,
                        "difference_order": difference_order,
                        "transform_name": transform_name_for_order(difference_order),
                        "training_smoothing_window": smoothing_window,
                        "lookback_steps": lookback_steps,
                        "horizon_steps": horizon_steps,
                        "lookback_duration": lookback_duration,
                        "horizon_duration": horizon_duration,
                        "prepared_frame": prepared_frame,
                        "scaler_row": scaler_row,
                        "train_windows": train_windows,
                        "test_windows": test_windows,
                    }
                )
                window_rows.append(
                    {
                        "granularity": granularity,
                        "candidate_label": candidate_label,
                        "status": "windows_prepared",
                        "difference_order": difference_order,
                        "transform_name": transform_name_for_order(difference_order),
                        "training_smoothing_window": smoothing_window,
                        "lookback_duration": lookback_duration,
                        "lookback_steps": lookback_steps,
                        "horizon_duration": horizon_duration,
                        "horizon_steps": horizon_steps,
                        "train_windows": len(train_windows["x"]),
                        "test_windows": len(test_windows["x"]),
                    }
                )

    scaling_summary_frame = pd.concat(scaling_summaries, ignore_index=True) if scaling_summaries else pd.DataFrame()
    mlp_window_summary = pd.DataFrame(window_rows)
    return candidate_specs, scaling_summary_frame, mlp_window_summary


def run_mlp_test_comparison(
    candidate_specs: list[dict[str, Any]],
    scaling_summary: pd.DataFrame,
    analysis_policy: dict[str, Any],
    write_full_forecasts: bool,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Forecast the chronological test split for every configured MLP candidate."""
    del scaling_summary
    mlp_config = analysis_policy.get("mlp", {})
    if not bool(mlp_config.get("enabled", False)) or not candidate_specs:
        return {
            "mlp_forecasts": pd.DataFrame(),
            "mlp_test_comparison": pd.DataFrame(),
            "mlp_training_history": pd.DataFrame(),
            "mlp_training_summary": pd.DataFrame(),
        }

    metric_rows = []
    test_forecasts = []
    training_history_frames = []
    candidate_specs = select_configured_candidate_specs(candidate_specs, mlp_config)
    learning_rates = mlp_config.get("learning_rate_grid", mlp_config.get("initial_learning_rate_grid", [0.001]))
    model_variants = configured_mlp_model_variants(mlp_config)
    candidate_specs = limit_sequence(candidate_specs, mlp_config.get("candidate_limit"))
    learning_rates = limit_sequence([float(value) for value in learning_rates], mlp_config.get("learning_rate_limit"))
    total_models = sum(
        1
        for candidate in candidate_specs
        if not candidate["train_windows"]["x"].empty and not candidate["test_windows"]["x"].empty
        for _ in learning_rates_for_candidate(candidate, learning_rates, mlp_config)
        for _ in model_variants
    )
    completed_models = 0
    run_started = perf_counter()
    if total_models:
        print(
            "[MLP] Starting candidate review: "
            f"{len(candidate_specs)} candidates, {len(learning_rates)} learning rates, "
            f"{len(model_variants)} model variants, {total_models} model fits. "
            f"accelerator={mlp_config.get('accelerator', 'auto')} "
            f"windows_batch_size={mlp_config.get('windows_batch_size', 1024)}",
            flush=True,
        )

    for candidate_index, candidate in enumerate(candidate_specs, start=1):
        train_windows = candidate["train_windows"]
        test_windows = candidate["test_windows"]
        if train_windows["x"].empty or test_windows["x"].empty:
            print(
                f"[MLP] Skipping candidate {candidate_index}/{len(candidate_specs)}: "
                f"{candidate['candidate_label']} has empty train/test windows.",
                flush=True,
            )
            continue

        print(
            f"[MLP] Candidate {candidate_index}/{len(candidate_specs)}: "
            f"{candidate['candidate_label']} | train_windows={len(train_windows['x'])} "
            f"test_windows={len(test_windows['x'])}",
            flush=True,
        )
        candidate_settings = mlp_candidate_settings(candidate, mlp_config)
        candidate_learning_rates = learning_rates_for_candidate(candidate, learning_rates, mlp_config)
        for variant in model_variants:
            variant_config = mlp_config_for_candidate(
                mlp_config_for_variant(mlp_config, variant),
                candidate_settings,
            )
            hidden_layer_sizes = select_hidden_layer_sizes(candidate["lookback_steps"], variant_config)
            hidden_units = int(hidden_layer_sizes[0])
            model_name = mlp_model_name(variant_config)
            for learning_rate_index, learning_rate_init in enumerate(candidate_learning_rates, start=1):
                model_started = perf_counter()
                print(
                    f"[MLP] Training {completed_models + 1}/{total_models}: "
                    f"candidate={candidate['candidate_label']} "
                    f"variant={variant_config['name']} "
                    f"hidden_layers={hidden_layer_sizes} "
                    f"lr={float(learning_rate_init):g} "
                    f"({learning_rate_index}/{len(candidate_learning_rates)} for candidate)",
                    flush=True,
                )
                test_forecast, warning_messages, training_history = forecast_mlp_candidate(
                    candidate=candidate,
                    hidden_layer_sizes=hidden_layer_sizes,
                    learning_rate_init=float(learning_rate_init),
                    mlp_config=variant_config,
                )
                if not training_history.empty:
                    training_history["model"] = model_name
                    training_history["model_variant"] = str(variant_config["name"])
                    training_history["engine"] = str(variant_config.get("engine", "neuralforecast"))
                    training_history["granularity"] = candidate["granularity"]
                    training_history["candidate_label"] = candidate["candidate_label"]
                    training_history["difference_order"] = candidate["difference_order"]
                    training_history["transform_name"] = candidate["transform_name"]
                    training_history["training_smoothing_window"] = candidate["training_smoothing_window"]
                    training_history["learning_rate_init"] = float(learning_rate_init)
                    training_history["hidden_layer_sizes"] = repr(hidden_layer_sizes)
                    training_history["num_layers"] = int(variant_config.get("num_layers", len(hidden_layer_sizes)))
                    training_history["selected_role"] = candidate.get("selected_role", "")
                    training_history_frames.append(training_history)
                if test_forecast.empty:
                    completed_models += 1
                    print(
                        f"[MLP] Finished {completed_models}/{total_models}: no aligned forecasts produced.",
                        flush=True,
                    )
                    continue
                test_metrics = forecast_metrics(test_forecast["y"], test_forecast["forecast"])
                model_seconds = perf_counter() - model_started
                completed_models += 1
                elapsed_seconds = perf_counter() - run_started
                average_seconds = elapsed_seconds / completed_models
                remaining_seconds = max(total_models - completed_models, 0) * average_seconds
                print(
                    f"[MLP] Finished {completed_models}/{total_models} in {format_duration(model_seconds)} | "
                    f"MAE={test_metrics['mae']:.4f} RMSE={test_metrics['rmse']:.4f} R2={test_metrics['r2']:.4f} | "
                    f"avg/model={format_duration(average_seconds)} ETA={format_duration(remaining_seconds)} | "
                    f"warnings={len(warning_messages)}",
                    flush=True,
                )
                test_forecast["model"] = model_name
                test_forecast["model_variant"] = str(variant_config["name"])
                test_forecast["engine"] = str(variant_config.get("engine", "neuralforecast"))
                test_forecast["granularity"] = candidate["granularity"]
                test_forecast["split"] = "test"
                test_forecast["candidate_label"] = candidate["candidate_label"]
                test_forecast["difference_order"] = candidate["difference_order"]
                test_forecast["transform_name"] = candidate["transform_name"]
                test_forecast["training_smoothing_window"] = candidate["training_smoothing_window"]
                test_forecast["learning_rate_init"] = float(learning_rate_init)
                test_forecast["hidden_layer_sizes"] = repr(hidden_layer_sizes)
                test_forecast["selected_role"] = candidate.get("selected_role", "")
                test_forecast["forecast_output_scale"] = str(variant_config.get("forecast_output_scale", "original"))
                test_forecasts.append(test_forecast)
                metric_rows.append(
                    {
                        "model": model_name,
                        "model_variant": str(variant_config["name"]),
                        "split": "test",
                        "candidate_label": candidate["candidate_label"],
                        "granularity": candidate["granularity"],
                        "difference_order": candidate["difference_order"],
                        "transform_name": candidate["transform_name"],
                        "training_smoothing_window": candidate["training_smoothing_window"],
                        "lookback_steps": candidate["lookback_steps"],
                        "horizon_steps": candidate["horizon_steps"],
                        "lookback_duration": candidate["lookback_duration"],
                        "horizon_duration": candidate["horizon_duration"],
                        "hidden_units": hidden_units,
                        "second_hidden_units": hidden_layer_sizes[1] if len(hidden_layer_sizes) > 1 else np.nan,
                        "hidden_layer_sizes": repr(hidden_layer_sizes),
                        "forecast_output_scale": str(variant_config.get("forecast_output_scale", "original")),
                        "learning_rate_init": float(learning_rate_init),
                        "selected_role": candidate.get("selected_role", ""),
                        "engine": str(variant_config.get("engine", "neuralforecast")),
                        "optimizer": str(variant_config.get("optimizer", variant_config.get("solver", "adam"))),
                        "num_layers": int(variant_config.get("num_layers", len(hidden_layer_sizes))),
                        "min_steps": int(variant_config.get("min_steps", 5000)),
                        "max_steps": int(variant_config.get("max_steps", 7500)),
                        "accelerator": str(variant_config.get("accelerator", "auto")),
                        "windows_batch_size": int(variant_config.get("windows_batch_size", 1024)),
                        "dataloader_num_workers": int(variant_config.get("dataloader_num_workers", 0)),
                        "training_seconds": model_seconds,
                        "warning_count": len(warning_messages),
                        "warnings": "; ".join(warning_messages),
                        **test_metrics,
                    }
                )

    test_metrics_frame = pd.DataFrame(metric_rows)
    if test_metrics_frame.empty:
        return {
            "mlp_forecasts": pd.DataFrame(),
            "mlp_test_comparison": pd.DataFrame(),
            "mlp_training_history": (
                pd.concat(training_history_frames, ignore_index=True)
                if training_history_frames
                else pd.DataFrame()
            ),
            "mlp_training_summary": pd.DataFrame(),
        }

    test_metrics_frame = test_metrics_frame.sort_values(
        ["granularity", "difference_order", "training_smoothing_window", "model_variant", "learning_rate_init"]
    ).reset_index(drop=True)
    test_metrics_frame["selection_mode"] = str(mlp_config.get("selection_mode", "test_comparison"))
    training_history_frame = (
        pd.concat(training_history_frames, ignore_index=True)
        if training_history_frames
        else pd.DataFrame()
    )
    if not training_history_frame.empty:
        write_csv_output(training_history_frame, output_dir / "training_results" / "mlp_training_history.csv")
    training_summary_frame = build_training_summary_frame(training_history_frame, test_metrics_frame)
    print(
        f"[MLP] Completed candidate review: {len(test_metrics_frame)} scored model fits "
        f"in {format_duration(perf_counter() - run_started)}.",
        flush=True,
    )

    forecast_frame = pd.concat(test_forecasts, ignore_index=True)
    if write_full_forecasts:
        write_csv_output(forecast_frame, output_dir / "mlp_forecasts.csv")

    return {
        "mlp_forecasts": forecast_frame,
        "mlp_test_comparison": test_metrics_frame.copy(),
        "mlp_training_history": training_history_frame,
        "mlp_training_summary": training_summary_frame,
    }


def run_lstm_test_comparison(
    candidate_specs: list[dict[str, Any]],
    analysis_policy: dict[str, Any],
    write_full_forecasts: bool,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Forecast the chronological test split for every configured LSTM candidate."""
    lstm_config = analysis_policy.get("lstm", {})
    if not bool(lstm_config.get("enabled", False)) or not candidate_specs:
        return {
            "lstm_forecasts": pd.DataFrame(),
            "lstm_test_comparison": pd.DataFrame(),
            "lstm_training_history": pd.DataFrame(),
            "lstm_training_summary": pd.DataFrame(),
        }

    metric_rows = []
    test_forecasts = []
    training_history_frames = []
    candidate_specs = select_configured_candidate_specs(candidate_specs, lstm_config)
    learning_rates = lstm_config.get("learning_rate_grid", [0.001])
    model_variants = configured_lstm_model_variants(lstm_config)
    candidate_specs = limit_sequence(candidate_specs, lstm_config.get("candidate_limit"))
    learning_rates = limit_sequence([float(value) for value in learning_rates], lstm_config.get("learning_rate_limit"))
    total_models = sum(
        1
        for candidate in candidate_specs
        if not candidate["train_windows"]["x"].empty and not candidate["test_windows"]["x"].empty
        for _ in learning_rates_for_candidate(candidate, learning_rates, lstm_config)
        for _ in model_variants
    )
    completed_models = 0
    run_started = perf_counter()
    if total_models:
        print(
            "[LSTM] Starting candidate review: "
            f"{len(candidate_specs)} candidates, {len(learning_rates)} default learning rates, "
            f"{len(model_variants)} model variants, {total_models} model fits. "
            f"accelerator={lstm_config.get('accelerator', 'auto')} "
            f"windows_batch_size={lstm_config.get('windows_batch_size', 1024)}",
            flush=True,
        )

    for candidate_index, candidate in enumerate(candidate_specs, start=1):
        train_windows = candidate["train_windows"]
        test_windows = candidate["test_windows"]
        if train_windows["x"].empty or test_windows["x"].empty:
            print(
                f"[LSTM] Skipping candidate {candidate_index}/{len(candidate_specs)}: "
                f"{candidate['candidate_label']} has empty train/test windows.",
                flush=True,
            )
            continue

        print(
            f"[LSTM] Candidate {candidate_index}/{len(candidate_specs)}: "
            f"{candidate['candidate_label']} | train_windows={len(train_windows['x'])} "
            f"test_windows={len(test_windows['x'])}",
            flush=True,
        )
        candidate_settings = mlp_candidate_settings(candidate, lstm_config)
        candidate_learning_rates = learning_rates_for_candidate(candidate, learning_rates, lstm_config)
        for variant in model_variants:
            variant_config = lstm_config_for_candidate(
                lstm_config_for_variant(lstm_config, variant),
                candidate_settings,
            )
            encoder_hidden_size = select_lstm_hidden_size(candidate["lookback_steps"], variant_config)
            decoder_hidden_size = select_lstm_decoder_hidden_size(encoder_hidden_size, variant_config)
            model_name = lstm_model_name(variant_config)
            for learning_rate_index, learning_rate_init in enumerate(candidate_learning_rates, start=1):
                model_started = perf_counter()
                print(
                    f"[LSTM] Training {completed_models + 1}/{total_models}: "
                    f"candidate={candidate['candidate_label']} "
                    f"variant={variant_config['name']} "
                    f"encoder_layers={int(variant_config.get('encoder_n_layers', 1))} "
                    f"decoder_layers={int(variant_config.get('decoder_layers', 1))} "
                    f"hidden={encoder_hidden_size} "
                    f"lr={float(learning_rate_init):g} "
                    f"({learning_rate_index}/{len(candidate_learning_rates)} for candidate)",
                    flush=True,
                )
                test_forecast, warning_messages, training_history = forecast_lstm_candidate(
                    candidate=candidate,
                    encoder_hidden_size=encoder_hidden_size,
                    decoder_hidden_size=decoder_hidden_size,
                    learning_rate_init=float(learning_rate_init),
                    lstm_config=variant_config,
                )
                if not training_history.empty:
                    training_history["model"] = model_name
                    training_history["model_variant"] = str(variant_config["name"])
                    training_history["engine"] = str(variant_config.get("engine", "neuralforecast"))
                    training_history["granularity"] = candidate["granularity"]
                    training_history["candidate_label"] = candidate["candidate_label"]
                    training_history["difference_order"] = candidate["difference_order"]
                    training_history["transform_name"] = candidate["transform_name"]
                    training_history["training_smoothing_window"] = candidate["training_smoothing_window"]
                    training_history["learning_rate_init"] = float(learning_rate_init)
                    training_history["encoder_n_layers"] = int(variant_config.get("encoder_n_layers", 1))
                    training_history["decoder_layers"] = int(variant_config.get("decoder_layers", 1))
                    training_history["encoder_hidden_size"] = encoder_hidden_size
                    training_history["decoder_hidden_size"] = decoder_hidden_size
                    training_history["num_layers"] = int(variant_config.get("encoder_n_layers", 1))
                    training_history["selected_role"] = candidate.get("selected_role", "")
                    training_history_frames.append(training_history)
                if test_forecast.empty:
                    completed_models += 1
                    print(
                        f"[LSTM] Finished {completed_models}/{total_models}: no aligned forecasts produced.",
                        flush=True,
                    )
                    continue
                test_metrics = forecast_metrics(test_forecast["y"], test_forecast["forecast"])
                model_seconds = perf_counter() - model_started
                completed_models += 1
                elapsed_seconds = perf_counter() - run_started
                average_seconds = elapsed_seconds / completed_models
                remaining_seconds = max(total_models - completed_models, 0) * average_seconds
                print(
                    f"[LSTM] Finished {completed_models}/{total_models} in {format_duration(model_seconds)} | "
                    f"MAE={test_metrics['mae']:.4f} RMSE={test_metrics['rmse']:.4f} R2={test_metrics['r2']:.4f} | "
                    f"avg/model={format_duration(average_seconds)} ETA={format_duration(remaining_seconds)} | "
                    f"warnings={len(warning_messages)}",
                    flush=True,
                )
                test_forecast["model"] = model_name
                test_forecast["model_variant"] = str(variant_config["name"])
                test_forecast["engine"] = str(variant_config.get("engine", "neuralforecast"))
                test_forecast["granularity"] = candidate["granularity"]
                test_forecast["split"] = "test"
                test_forecast["candidate_label"] = candidate["candidate_label"]
                test_forecast["difference_order"] = candidate["difference_order"]
                test_forecast["transform_name"] = candidate["transform_name"]
                test_forecast["training_smoothing_window"] = candidate["training_smoothing_window"]
                test_forecast["learning_rate_init"] = float(learning_rate_init)
                test_forecast["encoder_n_layers"] = int(variant_config.get("encoder_n_layers", 1))
                test_forecast["decoder_layers"] = int(variant_config.get("decoder_layers", 1))
                test_forecast["encoder_hidden_size"] = encoder_hidden_size
                test_forecast["decoder_hidden_size"] = decoder_hidden_size
                test_forecast["selected_role"] = candidate.get("selected_role", "")
                test_forecast["forecast_output_scale"] = str(variant_config.get("forecast_output_scale", "original"))
                test_forecasts.append(test_forecast)
                metric_rows.append(
                    {
                        "model": model_name,
                        "model_variant": str(variant_config["name"]),
                        "split": "test",
                        "candidate_label": candidate["candidate_label"],
                        "granularity": candidate["granularity"],
                        "difference_order": candidate["difference_order"],
                        "transform_name": candidate["transform_name"],
                        "training_smoothing_window": candidate["training_smoothing_window"],
                        "lookback_steps": candidate["lookback_steps"],
                        "horizon_steps": candidate["horizon_steps"],
                        "lookback_duration": candidate["lookback_duration"],
                        "horizon_duration": candidate["horizon_duration"],
                        "forecast_output_scale": str(variant_config.get("forecast_output_scale", "original")),
                        "learning_rate_init": float(learning_rate_init),
                        "selected_role": candidate.get("selected_role", ""),
                        "engine": str(variant_config.get("engine", "neuralforecast")),
                        "encoder_n_layers": int(variant_config.get("encoder_n_layers", 1)),
                        "encoder_hidden_size": encoder_hidden_size,
                        "decoder_layers": int(variant_config.get("decoder_layers", 1)),
                        "decoder_hidden_size": decoder_hidden_size,
                        "recurrent": bool(variant_config.get("recurrent", False)),
                        "encoder_dropout": float(variant_config.get("encoder_dropout", 0.0)),
                        "min_steps": int(variant_config.get("min_steps", 5000)),
                        "max_steps": int(variant_config.get("max_steps", 7500)),
                        "accelerator": str(variant_config.get("accelerator", "auto")),
                        "windows_batch_size": int(variant_config.get("windows_batch_size", 1024)),
                        "dataloader_num_workers": int(variant_config.get("dataloader_num_workers", 0)),
                        "training_seconds": model_seconds,
                        "warning_count": len(warning_messages),
                        "warnings": "; ".join(warning_messages),
                        **test_metrics,
                    }
                )

    test_metrics_frame = pd.DataFrame(metric_rows)
    if test_metrics_frame.empty:
        return {
            "lstm_forecasts": pd.DataFrame(),
            "lstm_test_comparison": pd.DataFrame(),
            "lstm_training_history": (
                pd.concat(training_history_frames, ignore_index=True)
                if training_history_frames
                else pd.DataFrame()
            ),
            "lstm_training_summary": pd.DataFrame(),
        }

    test_metrics_frame = test_metrics_frame.sort_values(
        ["granularity", "difference_order", "training_smoothing_window", "model_variant", "learning_rate_init"]
    ).reset_index(drop=True)
    test_metrics_frame["selection_mode"] = str(lstm_config.get("selection_mode", "lstm_test_comparison"))
    training_history_frame = (
        pd.concat(training_history_frames, ignore_index=True)
        if training_history_frames
        else pd.DataFrame()
    )
    if not training_history_frame.empty:
        write_csv_output(training_history_frame, output_dir / "training_results" / "lstm_training_history.csv")
    training_summary_frame = build_training_summary_frame(training_history_frame, test_metrics_frame)
    print(
        f"[LSTM] Completed candidate review: {len(test_metrics_frame)} scored model fits "
        f"in {format_duration(perf_counter() - run_started)}.",
        flush=True,
    )

    forecast_frame = pd.concat(test_forecasts, ignore_index=True)
    if write_full_forecasts:
        write_csv_output(forecast_frame, output_dir / "lstm_forecasts.csv")

    return {
        "lstm_forecasts": forecast_frame,
        "lstm_test_comparison": test_metrics_frame.copy(),
        "lstm_training_history": training_history_frame,
        "lstm_training_summary": training_summary_frame,
    }


def select_configured_candidate_specs(
    candidate_specs: list[dict[str, Any]],
    mlp_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Reduce preparation candidates to the selected set when configured."""
    if not bool(mlp_config.get("use_selected_candidate_combinations", False)):
        return candidate_specs

    selected_config = mlp_config.get("selected_candidate_combinations", [])
    if not isinstance(selected_config, list) or not selected_config:
        raise ValueError("use_selected_candidate_combinations is true but no selected candidates are configured.")

    selected_by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    for selected in selected_config:
        if not isinstance(selected, dict):
            raise TypeError("Each selected candidate combination must be an object.")
        selected_by_key[candidate_selection_key(selected)] = selected

    selected_specs: list[dict[str, Any]] = []
    for candidate in candidate_specs:
        selected = selected_by_key.get(candidate_selection_key(candidate))
        if selected is None:
            continue
        configured_candidate = dict(candidate)
        if "learning_rate_init" in selected:
            configured_candidate["selected_learning_rate_init"] = float(selected["learning_rate_init"])
        configured_candidate["selected_role"] = str(selected.get("role", ""))
        selected_specs.append(configured_candidate)

    matched_keys = {candidate_selection_key(candidate) for candidate in selected_specs}
    missing = set(selected_by_key) - matched_keys
    if missing:
        missing_labels = ", ".join(
            f"{granularity}/d{difference_order}/{smoothing_window}"
            for granularity, difference_order, smoothing_window in sorted(missing)
        )
        raise ValueError(f"Selected candidate combinations were not available in the generated grid: {missing_labels}")

    print(
        f"[MLP] Using {len(selected_specs)} selected candidate combinations from configuration.",
        flush=True,
    )
    return selected_specs


def candidate_selection_key(candidate: dict[str, Any]) -> tuple[str, int, str]:
    return (
        str(candidate["granularity"]),
        int(candidate["difference_order"]),
        str(candidate["training_smoothing_window"]),
    )


def learning_rates_for_candidate(
    candidate: dict[str, Any],
    default_learning_rates: list[float],
    mlp_config: dict[str, Any],
) -> list[float]:
    candidate_settings = mlp_candidate_settings(candidate, mlp_config)
    if isinstance(candidate_settings.get("learning_rate_grid"), list):
        return limit_sequence(
            [float(value) for value in candidate_settings["learning_rate_grid"]],
            mlp_config.get("learning_rate_limit"),
        )
    if "learning_rate_init" in candidate_settings:
        return [float(candidate_settings["learning_rate_init"])]
    if bool(mlp_config.get("use_selected_learning_rates", True)) and "selected_learning_rate_init" in candidate:
        return [float(candidate["selected_learning_rate_init"])]
    return default_learning_rates


def mlp_candidate_settings(candidate: dict[str, Any], mlp_config: dict[str, Any]) -> dict[str, Any]:
    configured = mlp_config.get("candidate_settings", {})
    if not isinstance(configured, dict):
        return {}
    by_label = configured.get(str(candidate.get("candidate_label", "")), {})
    return dict(by_label) if isinstance(by_label, dict) else {}


def configured_mlp_model_variants(mlp_config: dict[str, Any]) -> list[dict[str, Any]]:
    variants = mlp_config.get("model_variants", [])
    if not isinstance(variants, list) or not variants:
        return [
            {
                "name": "neuralforecast_single_hidden",
                "engine": str(mlp_config.get("engine", "neuralforecast")),
                "num_layers": int(mlp_config.get("num_layers", 1)),
                "hidden_units_strategy": str(mlp_config.get("hidden_units_strategy", "match_lookback")),
            }
        ]
    return [dict(variant) for variant in variants if isinstance(variant, dict)]


def mlp_config_for_variant(mlp_config: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    variant_config = dict(mlp_config)
    variant_config.update(variant)
    variant_config["name"] = str(variant.get("name", variant_config.get("engine", "mlp")))
    return variant_config


def mlp_config_for_candidate(mlp_config: dict[str, Any], candidate_settings: dict[str, Any]) -> dict[str, Any]:
    candidate_config = dict(mlp_config)
    for key, value in candidate_settings.items():
        if key in {"learning_rate_grid", "learning_rate_init"}:
            continue
        candidate_config[key] = value
    return candidate_config


def mlp_model_name(mlp_config: dict[str, Any]) -> str:
    engine = str(mlp_config.get("engine", "neuralforecast"))
    variant = str(mlp_config.get("name", engine))
    if engine == "neuralforecast":
        return f"NeuralForecast_MLP_{variant}"
    return f"MLP_{variant}"


def configured_lstm_model_variants(lstm_config: dict[str, Any]) -> list[dict[str, Any]]:
    variants = lstm_config.get("model_variants", [])
    if not isinstance(variants, list) or not variants:
        return [
            {
                "name": "neuralforecast_lstm_single_layer",
                "engine": str(lstm_config.get("engine", "neuralforecast")),
                "encoder_n_layers": int(lstm_config.get("encoder_n_layers", 1)),
                "decoder_layers": int(lstm_config.get("decoder_layers", 1)),
            }
        ]
    return [dict(variant) for variant in variants if isinstance(variant, dict)]


def lstm_config_for_variant(lstm_config: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    variant_config = dict(lstm_config)
    variant_config.update(variant)
    variant_config["name"] = str(variant.get("name", variant_config.get("engine", "lstm")))
    return variant_config


def lstm_config_for_candidate(lstm_config: dict[str, Any], candidate_settings: dict[str, Any]) -> dict[str, Any]:
    candidate_config = dict(lstm_config)
    for key, value in candidate_settings.items():
        if key in {"learning_rate_grid", "learning_rate_init"}:
            continue
        candidate_config[key] = value
    return candidate_config


def lstm_model_name(lstm_config: dict[str, Any]) -> str:
    engine = str(lstm_config.get("engine", "neuralforecast"))
    variant = str(lstm_config.get("name", engine))
    if engine == "neuralforecast":
        return f"NeuralForecast_LSTM_{variant}"
    return f"LSTM_{variant}"


def select_lstm_hidden_size(lookback_steps: int, lstm_config: dict[str, Any]) -> int:
    strategy = str(lstm_config.get("hidden_size_strategy", "match_lookback"))
    if strategy == "match_lookback":
        return int(lookback_steps)
    return int(lstm_config.get("encoder_hidden_size", lookback_steps))


def select_lstm_decoder_hidden_size(encoder_hidden_size: int, lstm_config: dict[str, Any]) -> int:
    strategy = str(lstm_config.get("decoder_hidden_size_strategy", "match_encoder"))
    if strategy == "match_encoder":
        return int(encoder_hidden_size)
    return int(lstm_config.get("decoder_hidden_size", encoder_hidden_size))


def add_scaled_target(frame: pd.DataFrame, scaler: Scaler) -> pd.DataFrame:
    scaled = frame.copy()
    scaled["y_scaled"] = apply_linear_scaler(scaled["y"], scaler)
    return scaled


def build_split_first_granularity_frame(
    raw_train_frame: pd.DataFrame,
    raw_test_frame: pd.DataFrame,
    id_key: str,
    granularity: str,
    target_column: str,
    timestamp_column: str,
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
) -> pd.DataFrame:
    """Apply aggregation after the chronological split, matching the assignment diagram."""
    fixed_policy = resampling_policy_with_fixed_origin(resampling_policy, raw_train_frame["ds"].iloc[0])
    train_frame = aggregate_forecasting_split(
        raw_train_frame,
        id_key,
        granularity,
        target_column,
        timestamp_column,
        granularity_options,
        fixed_policy,
    ).assign(split="train")
    test_frame = aggregate_forecasting_split(
        raw_test_frame,
        id_key,
        granularity,
        target_column,
        timestamp_column,
        granularity_options,
        fixed_policy,
    ).assign(split="test")
    return pd.concat([train_frame, test_frame], ignore_index=True)


def resampling_policy_with_fixed_origin(resampling_policy: dict[str, Any], origin: Any) -> dict[str, Any]:
    """Keep split-first resampling on one grid instead of re-anchoring each split."""
    fixed_policy = dict(resampling_policy)
    fixed_policy["origin"] = pd.Timestamp(origin)
    return fixed_policy


def aggregate_forecasting_split(
    split_frame: pd.DataFrame,
    id_key: str,
    granularity: str,
    target_column: str,
    timestamp_column: str,
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
) -> pd.DataFrame:
    output_granularity = None if granularity == "raw" else granularity_options.get(granularity)
    source_frame = split_frame.rename(
        columns={
            "ds": timestamp_column,
            "y": target_column,
            "y_scaled": f"{target_column}_scaled",
        }
    )
    source_frame = source_frame[[timestamp_column, target_column, f"{target_column}_scaled"]].copy()
    granular_frame = change_granularity(
        source_frame,
        output_granularity,
        timestamp_column=timestamp_column,
        resampling_policy=resampling_policy,
    )
    forecast_frame = build_forecasting_frame(granular_frame, id_key, target_column, timestamp_column)
    scaled_frame = build_forecasting_frame(
        granular_frame,
        id_key,
        f"{target_column}_scaled",
        timestamp_column,
    )[["ds", "y"]].rename(columns={"y": "y_scaled"})
    return forecast_frame.merge(scaled_frame, on="ds", how="inner")


def build_pre_aggregation_scaling_summary(
    prepared_frame: pd.DataFrame,
    scaler: Scaler,
    granularity: str,
    target_column: str,
    frequency: str,
    scaling_method: str,
    difference_order: int,
    smoothing_window: str,
) -> pd.DataFrame:
    """Describe the raw-train scaler applied before aggregation."""
    train_mask = prepared_frame["split"] == "train"
    test_mask = prepared_frame["split"] == "test"
    train_values = prepared_frame.loc[train_mask, "model_series"].dropna()
    return pd.DataFrame(
        [
            {
                "granularity": granularity,
                "frequency": frequency,
                "target_column": target_column,
                "scaler": scaling_method,
                "fit_split": "train",
                "scaled_series": "raw_target_before_aggregation",
                "difference_order": int(difference_order),
                "transform_name": transform_name_for_order(difference_order),
                "training_smoothing_window": smoothing_window,
                "train_rows": int(train_mask.sum()),
                "test_rows": int(test_mask.sum()),
                "train_non_null_rows": int(train_values.size),
                "train_mean": scaler.get("mean", np.nan),
                "train_std": scaler.get("std", np.nan),
                "train_min": scaler.get("min"),
                "train_max": scaler.get("max"),
                "train_scale": float(scaler.get("scale", np.nan)),
                "train_start": prepared_frame.loc[train_mask, "ds"].iloc[0],
                "train_end": prepared_frame.loc[train_mask, "ds"].iloc[-1],
                "test_start": prepared_frame.loc[test_mask, "ds"].iloc[0],
                "test_end": prepared_frame.loc[test_mask, "ds"].iloc[-1],
            }
        ]
    )


def build_transformed_mlp_frame(frame: pd.DataFrame, difference_order: int) -> pd.DataFrame:
    transformed = frame.copy()
    transformed["model_series"] = np.nan
    for split in ["train", "test"]:
        mask = transformed["split"] == split
        series = transformed.loc[mask, "y_scaled"].reset_index(drop=True)
        if difference_order == 0:
            transformed_series = series
        elif difference_order == 1:
            transformed_series = series.diff()
        elif difference_order == 2:
            transformed_series = series.diff().diff()
        else:
            raise ValueError(f"Unsupported difference order '{difference_order}'.")
        transformed.loc[mask, "model_series"] = transformed_series.to_numpy()
    return transformed


def apply_train_only_smoothing(
    transformed_frame: pd.DataFrame,
    smoothing_window: str,
    frequency: str,
) -> pd.DataFrame:
    """Apply the configured smoothing window to the train split model series only."""
    prepared = transformed_frame.copy()
    if smoothing_window == "none":
        return prepared

    window_steps = steps_for_duration(smoothing_window, frequency)
    train_mask = prepared["split"] == "train"
    train_series = prepared.loc[train_mask, "model_series"].reset_index(drop=True)
    prepared.loc[train_mask, "model_series"] = (
        train_series.rolling(window=window_steps, min_periods=window_steps).mean().to_numpy()
    )
    return prepared


def build_prepared_windows(
    prepared_frame: pd.DataFrame,
    split: str,
    lookback_steps: int,
    horizon_steps: int,
) -> WindowBundle:
    """Convert one prepared split into lag windows and aligned forecast targets."""
    split_frame = prepared_frame[prepared_frame["split"] == split].reset_index(drop=True)
    row_count = len(split_frame) - lookback_steps - horizon_steps + 1
    if row_count <= 0:
        return {
            "x": pd.DataFrame(),
            "y_model": pd.Series(dtype=float),
            "target_dates": pd.Series(dtype="datetime64[ns]"),
            "y_actual": pd.Series(dtype=float),
            "prev_y_1": pd.Series(dtype=float),
            "prev_y_2": pd.Series(dtype=float),
        }

    x_rows = []
    y_model_rows = []
    target_dates = []
    y_actual_rows = []
    prev_y_1 = []
    prev_y_2 = []

    series = split_frame["model_series"].reset_index(drop=True)
    for start in range(row_count):
        lag_slice = series.iloc[start : start + lookback_steps]
        target_position = start + lookback_steps + horizon_steps - 1
        target_value = series.iloc[target_position]
        if lag_slice.isna().any() or pd.isna(target_value):
            continue
        if target_position - 1 < 0:
            continue
        x_rows.append(lag_slice.to_list())
        y_model_rows.append(float(target_value))
        target_dates.append(split_frame.at[target_position, "ds"])
        y_actual_rows.append(_frame_float(split_frame, target_position, "y"))
        prev_y_1.append(_frame_float(split_frame, target_position - 1, "y"))
        prev_y_2.append(_frame_float(split_frame, target_position - 2, "y") if target_position - 2 >= 0 else np.nan)

    feature_names = [f"lag_{lookback_steps - index}" for index in range(lookback_steps)]
    return {
        "x": pd.DataFrame(x_rows, columns=feature_names),
        "y_model": pd.Series(y_model_rows),
        "target_dates": pd.Series(target_dates),
        "y_actual": pd.Series(y_actual_rows),
        "prev_y_1": pd.Series(prev_y_1),
        "prev_y_2": pd.Series(prev_y_2),
    }


def forecast_neural_mlp_candidate(
    candidate: dict[str, Any],
    hidden_units: int,
    learning_rate_init: float,
    mlp_config: dict[str, Any],
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Fit one NeuralForecast MLP on train data and score the chronological test window."""
    prepared = candidate["prepared_frame"].dropna(subset=["model_series"]).copy()
    if prepared.empty:
        return pd.DataFrame(columns=["ds", "y", "forecast"]), [], pd.DataFrame()

    test_size = int((prepared["split"] == "test").sum())
    if test_size <= 0:
        return pd.DataFrame(columns=["ds", "y", "forecast"]), [], pd.DataFrame()

    model_alias = f"MLP_lr_{format_learning_rate_alias(learning_rate_init)}"
    forecast_frame = prepared[["unique_id", "ds", "model_series"]].rename(columns={"model_series": "y"})
    dataloader_kwargs = {
        "num_workers": int(mlp_config.get("dataloader_num_workers", 0)),
        "pin_memory": bool(mlp_config.get("dataloader_pin_memory", False)),
    }
    model_kwargs: dict[str, Any] = {
        "h": int(candidate["horizon_steps"]),
        "input_size": int(candidate["lookback_steps"]),
        "num_layers": int(mlp_config.get("num_layers", 1)),
        "hidden_size": int(hidden_units),
        "max_steps": int(mlp_config.get("max_steps", 7500)),
        "learning_rate": float(learning_rate_init),
        "batch_size": int(mlp_config.get("batch_size", 1)),
        "windows_batch_size": int(mlp_config.get("windows_batch_size", 1024)),
        "inference_windows_batch_size": int(mlp_config.get("inference_windows_batch_size", -1)),
        "scaler_type": str(mlp_config.get("scaler_type", "identity")),
        "random_seed": int(mlp_config.get("random_state", 42)),
        "alias": model_alias,
        "min_steps": int(mlp_config.get("min_steps", 5000)),
        "accelerator": str(mlp_config.get("accelerator", "auto")),
        "devices": int(mlp_config.get("devices", 1)),
        "dataloader_kwargs": dataloader_kwargs,
        "logger": False,
        "enable_checkpointing": False,
        "enable_model_summary": False,
        "enable_progress_bar": False,
    }
    if "precision" in mlp_config:
        model_kwargs["precision"] = mlp_config["precision"]
    neural_model = NeuralForecastMLP(**model_kwargs)
    engine = NeuralForecast(models=[neural_model], freq=str(candidate["frequency"]))
    print(
        f"[MLP] Fitting/cross-validating {candidate['candidate_label']} "
        f"lr={learning_rate_init:g} test_size={test_size} horizon_steps={candidate['horizon_steps']}",
        flush=True,
    )
    cross_validation_frame = pd.DataFrame()
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        try:
            cross_validation = engine.cross_validation(
                df=forecast_frame,
                n_windows=None,
                val_size=0,
                test_size=test_size,
                step_size=1,
                refit=False,
                verbose=False,
            )
            cross_validation_frame = cast(pd.DataFrame, cross_validation)
            print(
                f"[MLP] Cross-validation returned {len(cross_validation_frame.index)} forecast rows for "
                f"{candidate['candidate_label']} lr={learning_rate_init:g}. Aligning forecasts...",
                flush=True,
            )
        except PermissionError:
            if int(mlp_config.get("dataloader_num_workers", 0)) <= 0:
                raise
            fallback_config = dict(mlp_config)
            fallback_config["dataloader_num_workers"] = 0
            print(
                "[MLP] DataLoader workers failed with a Windows permission error; "
                "retrying this model with dataloader_num_workers=0.",
                flush=True,
            )
            fallback_forecast, fallback_warnings, fallback_training_history = forecast_neural_mlp_candidate(
                candidate=candidate,
                hidden_units=hidden_units,
                learning_rate_init=learning_rate_init,
                mlp_config=fallback_config,
            )
            return fallback_forecast, [
                "DataLoader worker fallback used after Windows PermissionError.",
                *fallback_warnings,
            ], fallback_training_history
    warnings_seen = sorted({str(item.message) for item in caught_warnings})
    fitted_model = engine.models[0] if getattr(engine, "models", None) else neural_model
    training_history = build_training_history_frame(fitted_model)
    aligned_forecast = build_neural_mlp_test_forecast(
        cross_validation=cross_validation_frame,
        model_alias=model_alias,
        candidate=candidate,
        output_scale=str(mlp_config.get("forecast_output_scale", "original")),
    )
    print(
        f"[MLP] Aligned {len(aligned_forecast)} forecast rows for "
        f"{candidate['candidate_label']} lr={learning_rate_init:g}.",
        flush=True,
    )
    return aligned_forecast, warnings_seen, training_history


def forecast_mlp_candidate(
    candidate: dict[str, Any],
    hidden_layer_sizes: tuple[int, ...],
    learning_rate_init: float,
    mlp_config: dict[str, Any],
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    engine = str(mlp_config.get("engine", "neuralforecast"))
    if engine == "neuralforecast":
        return forecast_neural_mlp_candidate(
            candidate=candidate,
            hidden_units=int(hidden_layer_sizes[0]),
            learning_rate_init=learning_rate_init,
            mlp_config=mlp_config,
        )
    raise ValueError(f"Unsupported MLP engine '{engine}'.")


def forecast_lstm_candidate(
    candidate: dict[str, Any],
    encoder_hidden_size: int,
    decoder_hidden_size: int,
    learning_rate_init: float,
    lstm_config: dict[str, Any],
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    engine = str(lstm_config.get("engine", "neuralforecast"))
    if engine == "neuralforecast":
        return forecast_neural_lstm_candidate(
            candidate=candidate,
            encoder_hidden_size=encoder_hidden_size,
            decoder_hidden_size=decoder_hidden_size,
            learning_rate_init=learning_rate_init,
            lstm_config=lstm_config,
        )
    raise ValueError(f"Unsupported LSTM engine '{engine}'.")


def forecast_neural_lstm_candidate(
    candidate: dict[str, Any],
    encoder_hidden_size: int,
    decoder_hidden_size: int,
    learning_rate_init: float,
    lstm_config: dict[str, Any],
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Fit one NeuralForecast LSTM on train data and score the chronological test window."""
    prepared = candidate["prepared_frame"].dropna(subset=["model_series"]).copy()
    if prepared.empty:
        return pd.DataFrame(columns=["ds", "y", "forecast"]), [], pd.DataFrame()

    test_size = int((prepared["split"] == "test").sum())
    if test_size <= 0:
        return pd.DataFrame(columns=["ds", "y", "forecast"]), [], pd.DataFrame()

    model_alias = f"LSTM_lr_{format_learning_rate_alias(learning_rate_init)}"
    forecast_frame = prepared[["unique_id", "ds", "model_series"]].rename(columns={"model_series": "y"})
    dataloader_kwargs = {
        "num_workers": int(lstm_config.get("dataloader_num_workers", 0)),
        "pin_memory": bool(lstm_config.get("dataloader_pin_memory", False)),
    }
    model_kwargs: dict[str, Any] = {
        "h": int(candidate["horizon_steps"]),
        "input_size": int(candidate["lookback_steps"]),
        "h_train": int(lstm_config.get("h_train", 1)),
        "encoder_n_layers": int(lstm_config.get("encoder_n_layers", 1)),
        "encoder_hidden_size": int(encoder_hidden_size),
        "encoder_bias": bool(lstm_config.get("encoder_bias", True)),
        "encoder_dropout": float(lstm_config.get("encoder_dropout", 0.0)),
        "decoder_hidden_size": int(decoder_hidden_size),
        "decoder_layers": int(lstm_config.get("decoder_layers", 1)),
        "exclude_insample_y": bool(lstm_config.get("exclude_insample_y", False)),
        "recurrent": bool(lstm_config.get("recurrent", False)),
        "max_steps": int(lstm_config.get("max_steps", 7500)),
        "learning_rate": float(learning_rate_init),
        "batch_size": int(lstm_config.get("batch_size", 1)),
        "windows_batch_size": int(lstm_config.get("windows_batch_size", 1024)),
        "inference_windows_batch_size": int(lstm_config.get("inference_windows_batch_size", -1)),
        "scaler_type": str(lstm_config.get("scaler_type", "identity")),
        "random_seed": int(lstm_config.get("random_state", 42)),
        "alias": model_alias,
        "min_steps": int(lstm_config.get("min_steps", 5000)),
        "accelerator": str(lstm_config.get("accelerator", "auto")),
        "devices": int(lstm_config.get("devices", 1)),
        "dataloader_kwargs": dataloader_kwargs,
        "logger": False,
        "enable_checkpointing": False,
        "enable_model_summary": False,
        "enable_progress_bar": False,
    }
    if "precision" in lstm_config:
        model_kwargs["precision"] = lstm_config["precision"]
    neural_model = NeuralForecastLSTM(**model_kwargs)
    engine = NeuralForecast(models=[neural_model], freq=str(candidate["frequency"]))
    print(
        f"[LSTM] Fitting/cross-validating {candidate['candidate_label']} "
        f"lr={learning_rate_init:g} test_size={test_size} horizon_steps={candidate['horizon_steps']}",
        flush=True,
    )
    cross_validation_frame = pd.DataFrame()
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        try:
            cross_validation = engine.cross_validation(
                df=forecast_frame,
                n_windows=None,
                val_size=0,
                test_size=test_size,
                step_size=1,
                refit=False,
                verbose=False,
            )
            cross_validation_frame = cast(pd.DataFrame, cross_validation)
            print(
                f"[LSTM] Cross-validation returned {len(cross_validation_frame.index)} forecast rows for "
                f"{candidate['candidate_label']} lr={learning_rate_init:g}. Aligning forecasts...",
                flush=True,
            )
        except PermissionError:
            if int(lstm_config.get("dataloader_num_workers", 0)) <= 0:
                raise
            fallback_config = dict(lstm_config)
            fallback_config["dataloader_num_workers"] = 0
            print(
                "[LSTM] DataLoader workers failed with a Windows permission error; "
                "retrying this model with dataloader_num_workers=0.",
                flush=True,
            )
            fallback_forecast, fallback_warnings, fallback_training_history = forecast_neural_lstm_candidate(
                candidate=candidate,
                encoder_hidden_size=encoder_hidden_size,
                decoder_hidden_size=decoder_hidden_size,
                learning_rate_init=learning_rate_init,
                lstm_config=fallback_config,
            )
            return fallback_forecast, [
                "DataLoader worker fallback used after Windows PermissionError.",
                *fallback_warnings,
            ], fallback_training_history
    warnings_seen = sorted({str(item.message) for item in caught_warnings})
    fitted_model = engine.models[0] if getattr(engine, "models", None) else neural_model
    training_history = build_training_history_frame(fitted_model)
    aligned_forecast = build_neural_mlp_test_forecast(
        cross_validation=cross_validation_frame,
        model_alias=model_alias,
        candidate=candidate,
        output_scale=str(lstm_config.get("forecast_output_scale", "original")),
    )
    print(
        f"[LSTM] Aligned {len(aligned_forecast)} forecast rows for "
        f"{candidate['candidate_label']} lr={learning_rate_init:g}.",
        flush=True,
    )
    return aligned_forecast, warnings_seen, training_history


def build_training_history_frame(neural_model: Any) -> pd.DataFrame:
    """Return per-step NeuralForecast training loss captured during fitting."""
    train_trajectories = getattr(neural_model, "train_trajectories", [])
    rows = [{"step": int(step), "train_loss": float(loss)} for step, loss in train_trajectories if pd.notna(loss)]
    return build_loss_history_frame(rows)


def build_loss_history_frame(loss_history: Any) -> pd.DataFrame:
    if isinstance(loss_history, list) and loss_history and isinstance(loss_history[0], dict):
        rows = [
            {"step": int(row["step"]), "train_loss": float(row["train_loss"])}
            for row in loss_history
            if pd.notna(row.get("train_loss"))
        ]
    else:
        rows = [
            {"step": int(index), "train_loss": float(loss)}
            for index, loss in enumerate(list(loss_history), start=1)
            if pd.notna(loss)
        ]
    if not rows:
        return pd.DataFrame(columns=["step", "train_loss", "train_loss_rolling", "best_train_loss"])
    frame = pd.DataFrame(rows).drop_duplicates(subset=["step"], keep="last").sort_values("step").reset_index(drop=True)
    rolling_window = max(1, min(50, len(frame.index) // 20 or 1))
    frame["train_loss_rolling"] = frame["train_loss"].rolling(window=rolling_window, min_periods=1).mean()
    frame["best_train_loss"] = frame["train_loss"].cummin()
    return frame


def build_training_summary_frame(training_history: pd.DataFrame, test_metrics: pd.DataFrame) -> pd.DataFrame:
    if training_history.empty:
        return pd.DataFrame()
    group_columns = [
        column
        for column in ["granularity", "candidate_label", "model_variant", "learning_rate_init"]
        if column in training_history.columns
    ]
    summary = (
        training_history.sort_values("step")
        .groupby(group_columns, as_index=False)
        .tail(1)[group_columns + ["step", "train_loss", "best_train_loss"]]
        .rename(columns={"step": "training_steps", "train_loss": "final_train_loss"})
        .reset_index(drop=True)
    )
    if not test_metrics.empty:
        metric_columns = [
            column
            for column in ["mae", "rmse", "mape", "smape", "bias", "r2", "training_seconds"]
            if column in test_metrics.columns
        ]
        merge_columns = [column for column in group_columns if column in test_metrics.columns]
        summary = summary.merge(
            test_metrics[merge_columns + metric_columns],
            on=merge_columns,
            how="left",
        )
    return summary.sort_values(group_columns).reset_index(drop=True)


def build_neural_mlp_test_forecast(
    cross_validation: pd.DataFrame,
    model_alias: str,
    candidate: dict[str, Any],
    output_scale: str = "original",
) -> pd.DataFrame:
    test_windows = cast(WindowBundle, candidate["test_windows"])
    target_dates = test_windows["target_dates"]
    if not isinstance(target_dates, pd.Series):
        raise TypeError("Prepared windows must store target dates in a pandas Series.")
    target_date_set = set(pd.to_datetime(target_dates).to_list())

    if "cutoff" not in cross_validation.columns:
        selected = cross_validation[cross_validation["ds"].isin(target_date_set)].sort_values("ds").copy()
        return build_neural_mlp_forecast_from_final_rows(selected, model_alias, candidate, output_scale=output_scale)

    forecast_path = cross_validation.copy()
    forecast_path["ds"] = pd.to_datetime(forecast_path["ds"])
    forecast_path["cutoff"] = pd.to_datetime(forecast_path["cutoff"])
    horizon_offset = pd.to_timedelta(str(candidate["frequency"])) * int(candidate["horizon_steps"])
    forecast_path["horizon_offset"] = forecast_path["ds"] - forecast_path["cutoff"]
    selected = forecast_path[
        (forecast_path["horizon_offset"] == horizon_offset)
        & forecast_path["ds"].isin(target_date_set)
    ].sort_values(["cutoff", "ds"])
    if selected.empty:
        return pd.DataFrame(columns=["ds", "y", "forecast"])
    if int(candidate["horizon_steps"]) == 1:
        return build_neural_mlp_forecast_from_final_rows(selected, model_alias, candidate, output_scale=output_scale)

    records = []
    path_by_cutoff: dict[pd.Timestamp, pd.DataFrame] = {
        pd.Timestamp(cutoff): group.sort_values("ds")
        for cutoff, group in forecast_path.groupby("cutoff", sort=False)
    }
    for row in selected.itertuples(index=False):
        cutoff = pd.Timestamp(getattr(row, "cutoff"))
        target_date = pd.Timestamp(getattr(row, "ds"))
        cutoff_path = path_by_cutoff.get(cutoff)
        if cutoff_path is None:
            continue
        path_rows = cutoff_path[(cutoff_path["ds"] > cutoff) & (cutoff_path["ds"] <= target_date)]
        if len(path_rows) < int(candidate["horizon_steps"]):
            continue
        forecast_value, actual_value = reconstruct_neuralforecast_path(
            path_rows[model_alias].reset_index(drop=True),
            cutoff,
            target_date,
            candidate,
            output_scale=output_scale,
        )
        records.append({"ds": target_date, "y": actual_value, "forecast": forecast_value})

    return pd.DataFrame(records, columns=["ds", "y", "forecast"])


def build_neural_mlp_forecast_from_final_rows(
    selected: pd.DataFrame,
    model_alias: str,
    candidate: dict[str, Any],
    output_scale: str = "original",
) -> pd.DataFrame:
    if selected.empty:
        return pd.DataFrame(columns=["ds", "y", "forecast"])
    prepared_frame = cast(pd.DataFrame, candidate["prepared_frame"])
    split_windows = build_inverse_windows_for_dates(prepared_frame, selected["ds"])
    forecast = reconstruct_prepared_predictions(
        selected[model_alias].reset_index(drop=True),
        split_windows,
        cast(dict[str, Any], candidate["scaler_row"]),
        int(candidate["difference_order"]),
        output_scale=output_scale,
    )
    target_dates = split_windows["target_dates"]
    actual_values = actual_values_for_output_scale(
        split_windows,
        cast(dict[str, Any], candidate["scaler_row"]),
        output_scale,
    )
    if not isinstance(target_dates, pd.Series) or not isinstance(actual_values, pd.Series):
        raise TypeError("Prepared windows must store target dates and actual values in pandas Series objects.")
    return pd.DataFrame(
        {
            "ds": selected["ds"].reset_index(drop=True),
            "y": actual_values.reset_index(drop=True),
            "forecast": forecast.reset_index(drop=True),
        }
    )


def reconstruct_neuralforecast_path(
    predicted_model_values: pd.Series,
    cutoff: pd.Timestamp,
    target_date: pd.Timestamp,
    candidate: dict[str, Any],
    output_scale: str = "original",
) -> tuple[float, float]:
    prepared_frame = cast(pd.DataFrame, candidate["prepared_frame"]).reset_index(drop=True)
    scaler_row = cast(dict[str, Any], candidate["scaler_row"])
    date_to_position = {value: index for index, value in enumerate(pd.to_datetime(prepared_frame["ds"]))}
    cutoff_position = date_to_position[pd.Timestamp(cutoff)]
    target_position = date_to_position[pd.Timestamp(target_date)]
    actual_original = _frame_float(prepared_frame, target_position, "y")
    actual_value = output_value_for_scale(actual_original, scaler_row, output_scale)
    difference_order = int(candidate["difference_order"])

    if difference_order == 0:
        forecast_path = predicted_model_values.reset_index(drop=True)
        if output_scale == "original":
            forecast_path = inverse_scale_values(forecast_path, scaler_row)
        return float(forecast_path.iloc[-1]), actual_value

    if difference_order == 1:
        current_value = scale_original_value(_frame_float(prepared_frame, cutoff_position, "y"), scaler_row)
        forecast_differences = predicted_model_values.reset_index(drop=True)
        for predicted_difference in forecast_differences:
            current_value += float(predicted_difference)
        return output_reconstructed_scaled_value(current_value, scaler_row, output_scale), actual_value

    if difference_order == 2:
        if cutoff_position - 1 < 0:
            raise ValueError("Second-difference inverse forecast requires one observed value before the cutoff.")
        previous_2 = scale_original_value(_frame_float(prepared_frame, cutoff_position - 1, "y"), scaler_row)
        previous_1 = scale_original_value(_frame_float(prepared_frame, cutoff_position, "y"), scaler_row)
        forecast_second_differences = predicted_model_values.reset_index(drop=True)
        for predicted_second_difference in forecast_second_differences:
            next_value = float(predicted_second_difference) + 2 * previous_1 - previous_2
            previous_2, previous_1 = previous_1, next_value
        return output_reconstructed_scaled_value(previous_1, scaler_row, output_scale), actual_value

    raise ValueError(f"Unsupported difference order '{difference_order}'.")


def build_inverse_windows_for_dates(prepared_frame: pd.DataFrame, target_dates: pd.Series) -> WindowBundle:
    split_frame = prepared_frame[prepared_frame["split"] == "test"].reset_index(drop=True)
    date_to_position = {value: index for index, value in enumerate(split_frame["ds"])}
    y_actual = []
    prev_y_1 = []
    prev_y_2 = []

    for target_date in target_dates.reset_index(drop=True):
        position = date_to_position[target_date]
        y_actual.append(_frame_float(split_frame, position, "y"))
        prev_y_1.append(_frame_float(split_frame, position - 1, "y") if position - 1 >= 0 else np.nan)
        prev_y_2.append(_frame_float(split_frame, position - 2, "y") if position - 2 >= 0 else np.nan)

    return {
        "x": pd.DataFrame(),
        "y_model": pd.Series(dtype=float),
        "target_dates": target_dates.reset_index(drop=True),
        "y_actual": pd.Series(y_actual),
        "prev_y_1": pd.Series(prev_y_1),
        "prev_y_2": pd.Series(prev_y_2),
    }


def reconstruct_prepared_predictions(
    predicted_model_values: pd.Series,
    split_windows: WindowBundle,
    scaler_row: dict[str, Any],
    difference_order: int,
    output_scale: str = "original",
) -> pd.Series:
    previous_y_1 = split_windows["prev_y_1"]
    previous_y_2 = split_windows["prev_y_2"]
    if not isinstance(previous_y_1, pd.Series) or not isinstance(previous_y_2, pd.Series):
        raise TypeError("Prepared windows must store previous target values in pandas Series objects.")
    if difference_order == 0:
        forecast_scaled = predicted_model_values.reset_index(drop=True)
        return scaled_or_original_values(forecast_scaled, scaler_row, output_scale)
    if difference_order == 1:
        previous_scaled = scale_original_values(previous_y_1.reset_index(drop=True), scaler_row)
        forecast_scaled = previous_scaled + predicted_model_values.reset_index(drop=True)
        return scaled_or_original_values(forecast_scaled, scaler_row, output_scale)
    if difference_order == 2:
        previous_scaled_1 = scale_original_values(previous_y_1.reset_index(drop=True), scaler_row)
        previous_scaled_2 = scale_original_values(previous_y_2.reset_index(drop=True), scaler_row)
        forecast_scaled = predicted_model_values.reset_index(drop=True) + 2 * previous_scaled_1 - previous_scaled_2
        return scaled_or_original_values(forecast_scaled, scaler_row, output_scale)
    raise ValueError(f"Unsupported difference order '{difference_order}'.")


def inverse_prepared_predictions(
    predicted_model_values: pd.Series,
    split_windows: WindowBundle,
    scaler_row: dict[str, Any],
    difference_order: int,
    output_scale: str = "original",
) -> pd.Series:
    return reconstruct_prepared_predictions(
        predicted_model_values,
        split_windows,
        scaler_row,
        difference_order,
        output_scale,
    )


def actual_values_for_output_scale(
    split_windows: WindowBundle,
    scaler_row: dict[str, Any],
    output_scale: str,
) -> pd.Series:
    actual_values = split_windows["y_actual"]
    if not isinstance(actual_values, pd.Series):
        raise TypeError("Prepared windows must store actual values in a pandas Series object.")
    if output_scale == "scaled":
        return scale_original_values(actual_values.reset_index(drop=True), scaler_row)
    if output_scale == "original":
        return actual_values.reset_index(drop=True)
    raise ValueError(f"Unsupported forecast_output_scale '{output_scale}'.")


def output_value_for_scale(value: float, scaler_row: dict[str, Any], output_scale: str) -> float:
    if output_scale == "scaled":
        return scale_original_value(value, scaler_row)
    if output_scale == "original":
        return value
    raise ValueError(f"Unsupported forecast_output_scale '{output_scale}'.")


def output_reconstructed_scaled_value(value: float, scaler_row: dict[str, Any], output_scale: str) -> float:
    if output_scale == "scaled":
        return float(value)
    if output_scale == "original":
        return inverse_scale_value(value, scaler_row)
    raise ValueError(f"Unsupported forecast_output_scale '{output_scale}'.")


def scaled_or_original_values(values: pd.Series, scaler_row: dict[str, Any], output_scale: str) -> pd.Series:
    if output_scale == "scaled":
        return values.reset_index(drop=True)
    if output_scale == "original":
        return inverse_scale_values(values.reset_index(drop=True), scaler_row)
    raise ValueError(f"Unsupported forecast_output_scale '{output_scale}'.")


def inverse_scale_values(values: pd.Series, scaler: dict[str, Any]) -> pd.Series:
    if str(scaler["scaler"]) == "standard":
        return values * float(scaler["train_std"]) + float(scaler["train_mean"])
    if str(scaler["scaler"]) == "minmax":
        return values * float(scaler["train_scale"]) + float(scaler["train_min"])
    raise ValueError(f"Unsupported scaler '{scaler['scaler']}'.")


def inverse_scale_value(value: float, scaler: dict[str, Any]) -> float:
    return float(inverse_scale_values(pd.Series([value]), scaler).iloc[0])


def scale_original_values(values: pd.Series, scaler: dict[str, Any]) -> pd.Series:
    if str(scaler["scaler"]) == "standard":
        return (values - float(scaler["train_mean"])) / float(scaler["train_std"])
    if str(scaler["scaler"]) == "minmax":
        return (values - float(scaler["train_min"])) / float(scaler["train_scale"])
    raise ValueError(f"Unsupported scaler '{scaler['scaler']}'.")


def scale_original_value(value: float, scaler: dict[str, Any]) -> float:
    return float(scale_original_values(pd.Series([value]), scaler).iloc[0])


def select_hidden_units(lookback_steps: int, mlp_config: dict[str, Any]) -> int:
    strategy = str(mlp_config.get("hidden_units_strategy", "match_lookback"))
    if strategy == "match_lookback":
        return int(lookback_steps)
    return int(mlp_config.get("hidden_units", lookback_steps))


def select_hidden_layer_sizes(lookback_steps: int, mlp_config: dict[str, Any]) -> tuple[int, ...]:
    first_hidden_units = select_hidden_units(lookback_steps, mlp_config)
    return tuple(first_hidden_units for _ in range(max(1, int(mlp_config.get("num_layers", 1)))))


def format_learning_rate_alias(learning_rate_init: float) -> str:
    return f"{learning_rate_init:g}".replace("-", "m").replace(".", "p")


def limit_sequence(values: list[Any], configured_limit: Any) -> list[Any]:
    if configured_limit is None:
        return values
    limit = int(configured_limit)
    if limit <= 0:
        return values
    return values[:limit]


def format_duration(seconds: float) -> str:
    return str(timedelta(seconds=round(seconds)))


def build_candidate_label(granularity: str, difference_order: int, smoothing_window: str) -> str:
    return f"{granularity}_d{difference_order}_smooth_{smoothing_window}"


def smoothing_windows_for_granularity(protocol: dict[str, Any], granularity: str) -> list[str]:
    windows_by_granularity = protocol.get("train_only_smoothing_windows_by_granularity", {})
    if isinstance(windows_by_granularity, dict) and granularity in windows_by_granularity:
        return [str(value) for value in windows_by_granularity[granularity]]
    return [str(value) for value in protocol.get("train_only_smoothing_windows", ["none"])]


def transform_name_for_order(difference_order: int) -> str:
    names = {0: "level", 1: "first_difference", 2: "second_difference"}
    return names[int(difference_order)]


def forecast_arima(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    frequency: str,
    p_value: int,
    d_value: int,
    q_value: int,
    model_alias: str,
    arima_config: dict[str, Any],
) -> pd.DataFrame:
    """Fit one fixed-order univariate ARIMA and align predictions to holdout timestamps."""
    seasonal_order_values = list(cast(list[int] | tuple[int, ...], arima_config.get("seasonal_order", [0, 0, 0])))
    if len(seasonal_order_values) != 3:
        raise ValueError("arima.seasonal_order must contain exactly three values: [P, D, Q].")
    seasonal_order: tuple[int, int, int] = (
        int(seasonal_order_values[0]),
        int(seasonal_order_values[1]),
        int(seasonal_order_values[2]),
    )
    model = ARIMA(
        order=(p_value, d_value, q_value),
        season_length=int(arima_config.get("season_length", 1)),
        seasonal_order=seasonal_order,
        include_mean=d_value == 0,
        include_drift=d_value == 1,
        method=str(arima_config.get("method", "CSS-ML")),
        alias=model_alias,
    )
    forecast_engine = StatsForecast(models=[model], freq=frequency, n_jobs=1)
    alignment_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        forecast = cast(pd.DataFrame, forecast_engine.forecast(df=train_frame, h=len(test_frame.index)))

    forecast = forecast[["ds", model_alias]].rename(columns={model_alias: "forecast"})
    evaluated = test_frame[["ds", "y"]].merge(forecast, on="ds", how="inner")
    if len(evaluated.index) != len(test_frame.index):
        if len(forecast.index) != len(test_frame.index):
            raise ValueError(
                f"Forecast/test timestamp alignment failed for {model_alias}: "
                f"{len(evaluated.index)} aligned rows out of {len(test_frame.index)} test rows."
            )
        evaluated = test_frame[["ds", "y"]].reset_index(drop=True).copy()
        evaluated["forecast"] = forecast["forecast"].reset_index(drop=True)
        alignment_warnings.append(
            f"{model_alias} used positional forecast alignment because timestamp alignment matched "
            f"{len(evaluated.index) - 1} of {len(test_frame.index)} rows."
        )
    evaluated.attrs["warning_count"] = len(caught_warnings) + len(alignment_warnings)
    evaluated.attrs["warnings"] = sorted({str(item.message) for item in caught_warnings} | set(alignment_warnings))
    return evaluated


def forecast_arima_rolling_horizon(
    prepared_frame: pd.DataFrame,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    candidate: dict[str, Any],
    frequency: str,
    p_value: int,
    d_value: int,
    q_value: int,
    model_alias: str,
    arima_config: dict[str, Any],
    output_scale: str,
) -> pd.DataFrame:
    """Evaluate ARIMA as repeated fixed-horizon forecasts instead of one long test path."""
    horizon_steps = int(candidate["horizon_steps"])
    target_positions = rolling_target_positions(
        test_size=len(test_frame.index),
        horizon_steps=horizon_steps,
        max_windows=rolling_max_windows_for_granularity(
            arima_config,
            str(candidate["granularity"]),
            arima_config.get("rolling_max_windows"),
        ),
        stride=arima_config.get("rolling_stride"),
    )
    if not target_positions:
        raise ValueError("Rolling ARIMA evaluation has no valid target positions.")

    records = []
    warning_messages: set[str] = set()
    seasonal_order_values = list(cast(list[int] | tuple[int, ...], arima_config.get("seasonal_order", [0, 0, 0])))
    seasonal_order: tuple[int, int, int] = (
        int(seasonal_order_values[0]),
        int(seasonal_order_values[1]),
        int(seasonal_order_values[2]),
    )
    model = ARIMA(
        order=(p_value, d_value, q_value),
        season_length=int(arima_config.get("season_length", 1)),
        seasonal_order=seasonal_order,
        include_mean=d_value == 0,
        include_drift=d_value == 1,
        method=str(arima_config.get("method", "CSS-ML")),
        alias=model_alias,
    )
    forecast_engine = StatsForecast(models=[model], freq=frequency, n_jobs=1)
    for target_position in target_positions:
        cutoff_position = target_position - horizon_steps
        history_frame = (
            train_frame
            if cutoff_position < 0
            else pd.concat([train_frame, test_frame.iloc[: cutoff_position + 1]], ignore_index=True)
        )
        cutoff_date = pd.Timestamp(history_frame["ds"].iloc[-1])
        target_date = pd.Timestamp(test_frame["ds"].iloc[target_position])
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            forecast_path = cast(pd.DataFrame, forecast_engine.forecast(df=history_frame, h=horizon_steps))
        warning_messages.update(str(item.message) for item in caught_warnings)
        predicted_model_values = forecast_path[model_alias].reset_index(drop=True)
        forecast_value, actual_value = reconstruct_neuralforecast_path(
            predicted_model_values=predicted_model_values,
            cutoff=cutoff_date,
            target_date=target_date,
            candidate=candidate,
            output_scale=output_scale,
        )
        records.append({"ds": target_date, "y": actual_value, "forecast": forecast_value})

    evaluated = pd.DataFrame(records)
    evaluated.attrs["warning_count"] = len(warning_messages)
    evaluated.attrs["warnings"] = sorted(warning_messages)
    evaluated.attrs["rolling_windows"] = len(records)
    evaluated.attrs["rolling_horizon_steps"] = horizon_steps
    return evaluated


def forecast_arima_rolling_horizon_with_timeout(
    prepared_frame: pd.DataFrame,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    candidate: dict[str, Any],
    frequency: str,
    p_value: int,
    d_value: int,
    q_value: int,
    model_alias: str,
    arima_config: dict[str, Any],
    output_scale: str,
    timeout_seconds: int,
) -> pd.DataFrame:
    """Run the complete rolling ARIMA fit in a child process so timeout is real."""
    if timeout_seconds <= 0:
        return forecast_arima_rolling_horizon(
            prepared_frame=prepared_frame,
            train_frame=train_frame,
            test_frame=test_frame,
            candidate=candidate,
            frequency=frequency,
            p_value=p_value,
            d_value=d_value,
            q_value=q_value,
            model_alias=model_alias,
            arima_config=arima_config,
            output_scale=output_scale,
        )

    context = get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_forecast_arima_rolling_worker,
        args=(
            queue,
            prepared_frame,
            train_frame,
            test_frame,
            candidate,
            frequency,
            p_value,
            d_value,
            q_value,
            model_alias,
            arima_config,
            output_scale,
        ),
    )
    process.start()
    try:
        status, payload, attrs = queue.get(timeout=timeout_seconds)
    except Empty as exc:
        process.terminate()
        process.join(10)
        raise TimeoutError(f"{model_alias} rolling_horizon exceeded timeout of {timeout_seconds} seconds.") from exc
    process.join(10)
    if process.is_alive():
        process.terminate()
        process.join(10)
    if status == "error":
        raise RuntimeError(str(payload))
    forecast = cast(pd.DataFrame, payload)
    forecast.attrs = cast(dict[str, Any], attrs)
    return forecast


def _forecast_arima_rolling_worker(
    queue: Queue,
    prepared_frame: pd.DataFrame,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    candidate: dict[str, Any],
    frequency: str,
    p_value: int,
    d_value: int,
    q_value: int,
    model_alias: str,
    arima_config: dict[str, Any],
    output_scale: str,
) -> None:
    try:
        forecast = forecast_arima_rolling_horizon(
            prepared_frame=prepared_frame,
            train_frame=train_frame,
            test_frame=test_frame,
            candidate=candidate,
            frequency=frequency,
            p_value=p_value,
            d_value=d_value,
            q_value=q_value,
            model_alias=model_alias,
            arima_config=arima_config,
            output_scale=output_scale,
        )
        queue.put(("ok", forecast, dict(forecast.attrs)))
    except Exception as exc:  # pragma: no cover - subprocess defensive path
        queue.put(("error", f"{type(exc).__name__}: {exc}", {}))


def rolling_target_positions(
    test_size: int,
    horizon_steps: int,
    max_windows: Any = None,
    stride: Any = None,
) -> list[int]:
    """Select test target positions for rolling fixed-horizon evaluation."""
    positions = list(range(max(0, horizon_steps - 1), test_size))
    if not positions:
        return []
    if stride is not None:
        step = max(1, int(stride))
        positions = positions[::step]
    if max_windows is not None and int(max_windows) > 0 and len(positions) > int(max_windows):
        selected_indices = np.linspace(0, len(positions) - 1, int(max_windows), dtype=int)
        positions = [positions[index] for index in sorted(set(int(value) for value in selected_indices))]
    return positions


def rolling_max_windows_for_granularity(
    arima_config: dict[str, Any],
    granularity: str,
    default_max_windows: Any = None,
) -> int | None:
    """Resolve sampled rolling forecast windows by granularity."""
    configured = arima_config.get("rolling_max_windows_by_granularity", {})
    if isinstance(configured, dict) and granularity in configured:
        return int(configured[granularity])
    if default_max_windows is None:
        return None
    return int(default_max_windows)


def arima_evaluation_modes(arima_config: dict[str, Any]) -> list[str]:
    """Return ARIMA evaluation modes in configured order."""
    configured = arima_config.get("evaluation_modes")
    if isinstance(configured, list) and configured:
        modes = [str(mode) for mode in configured]
    else:
        modes = [str(arima_config.get("evaluation_mode", "direct_test_path"))]
    allowed = {"direct_test_path", "rolling_horizon"}
    invalid = [mode for mode in modes if mode not in allowed]
    if invalid:
        raise ValueError(f"Unsupported ARIMA evaluation mode(s): {', '.join(invalid)}")
    return list(dict.fromkeys(modes))


def forecast_arima_with_timeout(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    frequency: str,
    p_value: int,
    d_value: int,
    q_value: int,
    model_alias: str,
    arima_config: dict[str, Any],
    timeout_seconds: int,
) -> pd.DataFrame:
    """Run one ARIMA fit in a child process so slow orders can be skipped safely on Windows."""
    if timeout_seconds <= 0:
        return forecast_arima(train_frame, test_frame, frequency, p_value, d_value, q_value, model_alias, arima_config)

    context = get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_forecast_arima_worker,
        args=(queue, train_frame, test_frame, frequency, p_value, d_value, q_value, model_alias, arima_config),
    )
    process.start()
    # Read the queue before joining. On Windows, joining first can deadlock when
    # the child has already computed a large forecast frame but is blocked while
    # flushing it through the multiprocessing queue.
    try:
        status, payload, attrs = queue.get(timeout=timeout_seconds)
    except Empty as exc:
        process.terminate()
        process.join(10)
        raise TimeoutError(f"{model_alias} exceeded timeout of {timeout_seconds} seconds.") from exc
    process.join(10)
    if process.is_alive():
        process.terminate()
        process.join(10)
    if status == "error":
        raise RuntimeError(str(payload))
    forecast = cast(pd.DataFrame, payload)
    forecast.attrs = cast(dict[str, Any], attrs)
    return forecast


def _forecast_arima_worker(
    queue: Queue,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    frequency: str,
    p_value: int,
    d_value: int,
    q_value: int,
    model_alias: str,
    arima_config: dict[str, Any],
) -> None:
    try:
        forecast = forecast_arima(train_frame, test_frame, frequency, p_value, d_value, q_value, model_alias, arima_config)
        queue.put(("ok", forecast, dict(forecast.attrs)))
    except Exception as exc:  # pragma: no cover - subprocess defensive path
        queue.put(("error", f"{type(exc).__name__}: {exc}", {}))


def arima_timeout_seconds_for_granularity(
    arima_config: dict[str, Any],
    granularity: str,
    default_timeout_seconds: int,
) -> int:
    """Resolve the ARIMA fit timeout, allowing slower granularities to have larger caps."""
    configured = arima_config.get("timeout_seconds_by_granularity", {})
    if isinstance(configured, dict) and granularity in configured:
        return int(configured[granularity])
    return int(default_timeout_seconds)


def build_rolling_persistence_baseline(
    prepared_frame: pd.DataFrame,
    candidate: dict[str, Any],
    target_dates: pd.Series,
    output_scale: str,
    model_alias: str,
) -> pd.DataFrame:
    """Build a fixed-horizon persistence baseline for the same rolling target dates."""
    del model_alias
    prepared = prepared_frame.reset_index(drop=True)
    scaler_row = cast(dict[str, Any], candidate["scaler_row"])
    horizon_steps = int(candidate["horizon_steps"])
    date_to_position = {pd.Timestamp(value): index for index, value in enumerate(pd.to_datetime(prepared["ds"]))}
    records = []
    for target_date in pd.to_datetime(target_dates).reset_index(drop=True):
        target_position = date_to_position[pd.Timestamp(target_date)]
        cutoff_position = target_position - horizon_steps
        if cutoff_position < 0:
            continue
        actual = output_value_for_scale(_frame_float(prepared, target_position, "y"), scaler_row, output_scale)
        forecast = output_value_for_scale(_frame_float(prepared, cutoff_position, "y"), scaler_row, output_scale)
        records.append({"ds": pd.Timestamp(target_date), "y": actual, "forecast": forecast})
    return pd.DataFrame(records)


def build_candidate_train_test_frames(prepared_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return train/test StatsForecast frames for a prepared univariate candidate."""
    model_frame = prepared_frame.dropna(subset=["model_series"]).copy()
    model_frame["y"] = pd.to_numeric(model_frame["model_series"], errors="coerce")
    model_frame = model_frame.dropna(subset=["y"])
    train_frame = model_frame[model_frame["split"] == "train"][["unique_id", "ds", "y"]].reset_index(drop=True)
    test_frame = model_frame[model_frame["split"] == "test"][["unique_id", "ds", "y"]].reset_index(drop=True)
    if train_frame.empty or test_frame.empty:
        raise ValueError("Prepared univariate candidate has empty train or test frame after preprocessing.")
    return train_frame, test_frame


def reconstruct_arima_candidate_forecast(
    forecast_frame: pd.DataFrame,
    candidate: dict[str, Any],
    output_scale: str,
) -> pd.DataFrame:
    prepared_frame = cast(pd.DataFrame, candidate["prepared_frame"]).reset_index(drop=True)
    scaler_row = cast(dict[str, Any], candidate["scaler_row"])
    difference_order = int(candidate["difference_order"])
    split_windows = build_inverse_windows_for_dates(prepared_frame, forecast_frame["ds"])
    if difference_order == 0:
        forecast_values = scaled_or_original_values(forecast_frame["forecast"].reset_index(drop=True), scaler_row, output_scale)
    else:
        forecast_values = reconstruct_arima_forecast_path(
            forecast_frame["forecast"].reset_index(drop=True),
            prepared_frame,
            scaler_row,
            difference_order,
            output_scale,
        )
    actual_values = actual_values_for_output_scale(split_windows, scaler_row, output_scale)
    reconstructed = pd.DataFrame(
        {
            "ds": forecast_frame["ds"].reset_index(drop=True),
            "y": actual_values.reset_index(drop=True),
            "forecast": forecast_values.reset_index(drop=True),
        }
    )
    reconstructed.attrs = dict(forecast_frame.attrs)
    return reconstructed


def reconstruct_arima_forecast_path(
    predicted_model_values: pd.Series,
    prepared_frame: pd.DataFrame,
    scaler_row: dict[str, Any],
    difference_order: int,
    output_scale: str,
) -> pd.Series:
    train_frame = prepared_frame[prepared_frame["split"] == "train"].reset_index(drop=True)
    if train_frame.empty:
        raise ValueError("Cannot reconstruct ARIMA path without train observations.")
    if difference_order == 1:
        current_scaled = scale_original_value(_frame_float(train_frame, len(train_frame.index) - 1, "y"), scaler_row)
        reconstructed = []
        for predicted_difference in predicted_model_values:
            current_scaled += float(predicted_difference)
            reconstructed.append(output_reconstructed_scaled_value(current_scaled, scaler_row, output_scale))
        return pd.Series(reconstructed)
    if difference_order == 2:
        if len(train_frame.index) < 2:
            raise ValueError("Second-difference ARIMA reconstruction requires at least two train observations.")
        previous_2 = scale_original_value(_frame_float(train_frame, len(train_frame.index) - 2, "y"), scaler_row)
        previous_1 = scale_original_value(_frame_float(train_frame, len(train_frame.index) - 1, "y"), scaler_row)
        reconstructed = []
        for predicted_second_difference in predicted_model_values:
            next_value = float(predicted_second_difference) + 2 * previous_1 - previous_2
            previous_2, previous_1 = previous_1, next_value
            reconstructed.append(output_reconstructed_scaled_value(previous_1, scaler_row, output_scale))
        return pd.Series(reconstructed)
    raise ValueError(f"Unsupported ARIMA candidate preprocessing difference order '{difference_order}'.")


def forecast_exponential_smoothing(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    frequency: str,
    model_alias: str,
    smoothing_config: dict[str, Any],
    variant: dict[str, Any],
) -> pd.DataFrame:
    """Fit one exponential-smoothing variant and align predictions to holdout timestamps."""
    model_kind = str(variant.get("model", "simple"))
    if model_kind == "simple":
        model = SimpleExponentialSmoothingOptimized(alias=model_alias)
    elif model_kind == "holt":
        model = Holt(
            season_length=int(smoothing_config.get("season_length", 1)),
            error_type=str(variant.get("error_type", "A")),
            alias=model_alias,
        )
    elif model_kind == "auto_ets":
        model = AutoETS(
            season_length=int(smoothing_config.get("season_length", 1)),
            model=str(variant.get("ets_model", "ZZN")),
            damped=variant.get("damped"),
            alias=model_alias,
        )
    else:
        raise ValueError(f"Unsupported exponential smoothing model '{model_kind}'.")

    forecast_engine = StatsForecast(models=[model], freq=frequency, n_jobs=1)
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        forecast = cast(pd.DataFrame, forecast_engine.forecast(df=train_frame, h=len(test_frame.index)))

    forecast = forecast[["ds", model_alias]].rename(columns={model_alias: "forecast"})
    evaluated = test_frame[["ds", "y"]].merge(forecast, on="ds", how="inner")
    if len(evaluated.index) != len(test_frame.index):
        raise ValueError(
            f"Forecast/test timestamp alignment failed for {model_alias}: "
            f"{len(evaluated.index)} aligned rows out of {len(test_frame.index)} test rows."
        )
    evaluated.attrs["warning_count"] = len(caught_warnings)
    evaluated.attrs["warnings"] = sorted({str(item.message) for item in caught_warnings})
    return evaluated


def forecast_exponential_smoothing_rolling_horizon(
    prepared_frame: pd.DataFrame,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    candidate: dict[str, Any],
    variant: dict[str, Any],
    smoothing_config: dict[str, Any],
    output_scale: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate one ETS variant as repeated fixed-horizon forecasts."""
    horizon_steps = int(candidate["horizon_steps"])
    target_positions = rolling_target_positions(
        test_size=len(test_frame.index),
        horizon_steps=horizon_steps,
        max_windows=rolling_max_windows_for_granularity(
            smoothing_config,
            str(candidate["granularity"]),
            smoothing_config.get("rolling_max_windows"),
        ),
        stride=smoothing_config.get("rolling_stride"),
    )
    if not target_positions:
        raise ValueError("Rolling ETS evaluation has no valid target positions.")

    records = []
    warning_messages: set[str] = set()
    parameter_trace: list[dict[str, float]] = []
    for target_position in target_positions:
        cutoff_position = target_position - horizon_steps
        history_frame = (
            train_frame
            if cutoff_position < 0
            else pd.concat([train_frame, test_frame.iloc[: cutoff_position + 1]], ignore_index=True)
        )
        cutoff_date = pd.Timestamp(history_frame["ds"].iloc[-1])
        target_date = pd.Timestamp(test_frame["ds"].iloc[target_position])
        forecast_path, parameters, warnings_for_window = exponential_smoothing_forecast_path(
            history_frame["y"].to_numpy(dtype=np.float64),
            horizon_steps,
            variant,
        )
        warning_messages.update(warnings_for_window)
        parameter_trace.append(parameters)
        forecast_value, actual_value = reconstruct_neuralforecast_path(
            predicted_model_values=pd.Series(forecast_path),
            cutoff=cutoff_date,
            target_date=target_date,
            candidate=candidate,
            output_scale=output_scale,
        )
        records.append({"ds": target_date, "y": actual_value, "forecast": forecast_value})

    evaluated = pd.DataFrame(records)
    evaluated.attrs["warning_count"] = len(warning_messages)
    evaluated.attrs["warnings"] = sorted(warning_messages)
    evaluated.attrs["rolling_windows"] = len(records)
    evaluated.attrs["rolling_horizon_steps"] = horizon_steps
    parameter_summary = summarize_exponential_smoothing_parameters(parameter_trace)
    return evaluated, parameter_summary


def exponential_smoothing_forecast_path(
    history: np.ndarray,
    horizon_steps: int,
    variant: dict[str, Any],
) -> tuple[np.ndarray, dict[str, float], list[str]]:
    """Forecast model-space values for one rolling ETS history."""
    if history.size == 0:
        raise ValueError("ETS forecast requires at least one history observation.")
    kind = str(variant["kind"])
    if kind == "ses_fixed":
        alpha = float(variant["alpha"])
        return ses_fixed_forecast_path(history, horizon_steps, alpha), {"alpha": alpha}, []
    if kind == "holt_fixed":
        alpha = float(variant["alpha"])
        beta = float(variant["beta"])
        return holt_fixed_forecast_path(history, horizon_steps, alpha, beta), {"alpha": alpha, "beta": beta}, []
    return optimized_exponential_smoothing_forecast_path(history, horizon_steps, variant)


def ses_fixed_forecast_path(history: np.ndarray, horizon_steps: int, alpha: float) -> np.ndarray:
    level = float(history[0])
    for observed in history[1:]:
        level = alpha * float(observed) + (1.0 - alpha) * level
    return np.repeat(level, horizon_steps).astype(float)


def holt_fixed_forecast_path(history: np.ndarray, horizon_steps: int, alpha: float, beta: float) -> np.ndarray:
    level = float(history[0])
    trend = float(history[1] - history[0]) if history.size > 1 else 0.0
    for observed in history[1:]:
        previous_level = level
        previous_trend = trend
        level = alpha * float(observed) + (1.0 - alpha) * (previous_level + previous_trend)
        trend = beta * (level - previous_level) + (1.0 - beta) * previous_trend
    return np.array([level + (step + 1) * trend for step in range(horizon_steps)], dtype=float)


def optimized_exponential_smoothing_forecast_path(
    history: np.ndarray,
    horizon_steps: int,
    variant: dict[str, Any],
) -> tuple[np.ndarray, dict[str, float], list[str]]:
    model_kind = str(variant["kind"])
    alias = str(variant["name"])
    if model_kind == "ses_optimized":
        model = SimpleExponentialSmoothingOptimized(alias=alias)
    elif model_kind == "holt_optimized":
        model = Holt(season_length=1, error_type=str(variant.get("error_type", "A")), alias=alias)
    elif model_kind == "auto_ets":
        model = AutoETS(
            season_length=1,
            model=str(variant.get("ets_model", "ZZN")),
            damped=variant.get("damped"),
            alias=alias,
        )
    else:
        raise ValueError(f"Unsupported optimized ETS variant '{model_kind}'.")

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        fitted = model.fit(history)
        forecast = fitted.predict(horizon_steps)
    parameters = extract_optimized_exponential_smoothing_parameters(fitted, history)
    warning_messages = sorted({str(item.message) for item in caught_warnings})
    return np.asarray(forecast["mean"], dtype=float), parameters, warning_messages


def extract_optimized_exponential_smoothing_parameters(model: Any, history: np.ndarray) -> dict[str, float]:
    """Extract or recompute smoothing parameters from fitted StatsForecast ETS models."""
    if isinstance(model, SimpleExponentialSmoothingOptimized):
        return {"alpha": optimize_ses_alpha_like_statsforecast(history)}
    model_state = getattr(model, "model_", {})
    if not isinstance(model_state, dict) or "par" not in model_state:
        return {}
    parameters = np.asarray(model_state["par"], dtype=float)
    names = ["alpha", "beta", "gamma", "phi"]
    return {
        name: float(parameters[index])
        for index, name in enumerate(names)
        if index < len(parameters) and np.isfinite(parameters[index])
    }


def optimize_ses_alpha_like_statsforecast(history: np.ndarray) -> float:
    result = minimize_scalar(
        fun=ses_sse,
        bounds=(0.01, 0.99),
        args=(np.asarray(history, dtype=np.float64),),
        method="bounded",
    )
    return float(result.x)


def ses_sse(alpha: float, history: np.ndarray) -> float:
    forecast = float(history[0])
    total = 0.0
    for index in range(1, len(history)):
        forecast = alpha * float(history[index - 1]) + (1.0 - alpha) * forecast
        total += (float(history[index]) - forecast) ** 2
    return total


def summarize_exponential_smoothing_parameters(parameter_trace: list[dict[str, float]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for parameter in ["alpha", "beta", "gamma", "phi"]:
        values = [
            float(row[parameter])
            for row in parameter_trace
            if parameter in row and row[parameter] is not None and np.isfinite(float(row[parameter]))
        ]
        if not values:
            summary[parameter] = np.nan
            continue
        series = pd.Series(values, dtype=float)
        summary[parameter] = float(series.mean())
        summary[f"{parameter}_mean"] = float(series.mean())
        summary[f"{parameter}_median"] = float(series.median())
        summary[f"{parameter}_min"] = float(series.min())
        summary[f"{parameter}_max"] = float(series.max())
        summary[f"{parameter}_last"] = float(series.iloc[-1])
    return summary


def build_exponential_smoothing_candidate_fit_plan(
    candidate_specs: list[dict[str, Any]],
    smoothing_config: dict[str, Any],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    variants = exponential_smoothing_fit_variants(smoothing_config)
    plan = [(candidate, variant) for candidate in candidate_specs for variant in variants]
    return sorted(
        plan,
        key=lambda item: (
            arima_granularity_run_order(str(item[0]["granularity"])),
            str(item[0]["candidate_label"]),
            str(item[1]["family"]),
            str(item[1]["name"]),
        ),
    )


def exponential_smoothing_fit_variants(smoothing_config: dict[str, Any]) -> list[dict[str, Any]]:
    alpha_values = exponential_smoothing_alpha_grid(smoothing_config)
    beta_values = exponential_smoothing_beta_grid(smoothing_config)
    variants: list[dict[str, Any]] = []
    for alpha in alpha_values:
        variants.append(
            {
                "name": f"ses_alpha_{format_parameter_alias(alpha)}",
                "kind": "ses_fixed",
                "family": "SES",
                "parameter_source": "manual_grid",
                "alpha": alpha,
            }
        )
    for alpha in alpha_values:
        for beta in beta_values:
            if beta <= alpha + 1e-12:
                variants.append(
                    {
                        "name": f"holt_alpha_{format_parameter_alias(alpha)}_beta_{format_parameter_alias(beta)}",
                        "kind": "holt_fixed",
                        "family": "Holt",
                        "parameter_source": "manual_grid",
                        "alpha": alpha,
                        "beta": beta,
                    }
                )
    if bool(smoothing_config.get("include_optimized_references", True)):
        variants.extend(
            [
                {
                    "name": "ses_optimized_reference",
                    "kind": "ses_optimized",
                    "family": "SES",
                    "parameter_source": "statsforecast_optimized_reference",
                },
                {
                    "name": "holt_optimized_reference",
                    "kind": "holt_optimized",
                    "family": "Holt",
                    "parameter_source": "statsforecast_optimized_reference",
                    "error_type": str(smoothing_config.get("error_type", "A")),
                },
                {
                    "name": "auto_ets_nonseasonal_reference",
                    "kind": "auto_ets",
                    "family": "AutoETS",
                    "parameter_source": "statsforecast_optimized_reference",
                    "ets_model": str(smoothing_config.get("ets_model", "ZZN")),
                    "damped": smoothing_config.get("damped"),
                },
            ]
        )
    return variants


def exponential_smoothing_alpha_grid(smoothing_config: dict[str, Any]) -> list[float]:
    values = smoothing_config.get("alpha_grid", [round(value, 1) for value in np.arange(0.1, 1.0, 0.1)])
    return sorted({round(float(value), 6) for value in values})


def exponential_smoothing_beta_grid(smoothing_config: dict[str, Any]) -> list[float]:
    values = smoothing_config.get("beta_grid", [round(value, 1) for value in np.arange(0.0, 1.0, 0.1)])
    return sorted({round(float(value), 6) for value in values})


def format_parameter_alias(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def build_exponential_smoothing_planning_summary(
    candidate_specs: list[dict[str, Any]],
    smoothing_config: dict[str, Any],
) -> pd.DataFrame:
    variants = exponential_smoothing_fit_variants(smoothing_config)
    rows = []
    for candidate in candidate_specs:
        rows.append(
            {
                "granularity": candidate["granularity"],
                "candidate_label": candidate["candidate_label"],
                "preprocessing_difference_order": int(candidate["difference_order"]),
                "rolling_max_windows": rolling_max_windows_for_granularity(
                    smoothing_config,
                    str(candidate["granularity"]),
                    smoothing_config.get("rolling_max_windows"),
                ),
                "rolling_horizon_steps": int(candidate["horizon_steps"]),
                "manual_ses_models": sum(1 for variant in variants if variant["kind"] == "ses_fixed"),
                "manual_holt_models": sum(1 for variant in variants if variant["kind"] == "holt_fixed"),
                "optimized_reference_models": sum(
                    1 for variant in variants if variant["parameter_source"] == "statsforecast_optimized_reference"
                ),
                "total_models": len(variants),
            }
        )
    return pd.DataFrame(rows)


def write_exponential_smoothing_partial_outputs(
    output_dir: Path,
    metric_rows: list[dict[str, Any]],
    forecast_frames: list[pd.DataFrame],
    parameter_rows: list[dict[str, Any]],
    write_full_forecasts: bool,
) -> None:
    if metric_rows:
        metrics = pd.DataFrame(metric_rows)
        sort_columns = [
            column
            for column in ["granularity", "candidate_label", "smoothing_model_family", "model"]
            if column in metrics.columns
        ]
        if sort_columns:
            metrics = metrics.sort_values(sort_columns).reset_index(drop=True)
        write_csv_output(metrics, output_dir / "exponential_smoothing_metrics.csv")
        top3 = build_exponential_smoothing_top3_parameters(metrics)
        if not top3.empty:
            write_csv_output(top3, output_dir / "exponential_smoothing_top3_parameters.csv")
    if parameter_rows:
        parameters = pd.DataFrame(parameter_rows)
        write_csv_output(parameters, output_dir / "exponential_smoothing_parameters.csv")
    if write_full_forecasts and forecast_frames:
        forecasts = pd.concat(forecast_frames, ignore_index=True)
        write_csv_output(forecasts, output_dir / "exponential_smoothing_forecasts.csv")


def build_exponential_smoothing_top3_parameters(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty or "r2" not in metrics.columns:
        return pd.DataFrame()
    scored = metrics[pd.to_numeric(metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        return pd.DataFrame()
    scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    if scored.empty:
        return pd.DataFrame()
    scored = scored.sort_values(["candidate_label", "smoothing_model_family", "r2", "rmse", "mae"], ascending=[True, True, False, True, True])
    return scored.groupby(["candidate_label", "smoothing_model_family"], as_index=False).head(3).reset_index(drop=True)


def parse_arima_order(arima_config: dict[str, Any]) -> tuple[int, int, int]:
    order = cast(list[int] | tuple[int, int, int], arima_config.get("order", [1, 0, 1]))
    if len(order) != 3:
        raise ValueError("arima.order must contain exactly three values: [p, d, q].")
    return int(order[0]), int(order[1]), int(order[2])


def arima_orders_for_granularity(
    arima_config: dict[str, Any],
    granularity: str,
    lookback_steps: int,
) -> list[tuple[int, int, int]]:
    p_q_by_granularity = arima_config.get("p_q_values_by_granularity", {})
    if isinstance(p_q_by_granularity, dict) and granularity in p_q_by_granularity:
        p_q_values = [int(value) for value in p_q_by_granularity[granularity]]
    elif "p_q_values" in arima_config:
        p_q_values = [int(value) for value in arima_config["p_q_values"]]
    else:
        p_value, d_value, q_value = parse_arima_order(arima_config)
        return [(p_value, d_value, q_value)]

    del lookback_steps
    p_q_values = sorted({max(0, value) for value in p_q_values})
    d_by_granularity = arima_config.get("d_values_by_granularity", {})
    if isinstance(d_by_granularity, dict) and granularity in d_by_granularity:
        d_values = [int(value) for value in d_by_granularity[granularity]]
    else:
        d_values = [int(value) for value in arima_config.get("d_grid", [0, 1, 2])]
    return [(p_q, d_value, p_q) for p_q in p_q_values for d_value in d_values]


def arima_orders_for_candidate(
    arima_config: dict[str, Any],
    candidate: dict[str, Any],
) -> list[tuple[int, int, int, str]]:
    granularity = str(candidate["granularity"])
    prepared_frame = cast(pd.DataFrame, candidate["prepared_frame"])
    p_q_values = arima_p_q_pairs_for_candidate(arima_config, candidate, prepared_frame)
    preprocessing_difference_order = int(candidate["difference_order"])
    max_effective_difference_order = int(arima_config.get("max_effective_difference_order", 2))
    d_values = [int(value) for value in arima_config.get("d_grid", [0, 1])]
    d_by_granularity = arima_config.get("d_values_by_granularity", {})
    if isinstance(d_by_granularity, dict) and granularity in d_by_granularity:
        d_values = [int(value) for value in d_by_granularity[granularity]]
    d_values = sorted(
        {
            max(0, d_value)
            for d_value in d_values
            if preprocessing_difference_order + int(d_value) <= max_effective_difference_order
        }
    )
    if not d_values:
        d_values = [0]
    return [(p_value, d_value, q_value, source) for p_value, q_value, source in p_q_values for d_value in d_values]


def arima_p_q_pairs_for_candidate(
    arima_config: dict[str, Any],
    candidate: dict[str, Any],
    prepared_frame: pd.DataFrame,
) -> list[tuple[int, int, str]]:
    granularity = str(candidate["granularity"])
    pairs: list[tuple[int, int, str]] = []
    max_cap = arima_max_p_q_for_candidate(arima_config, prepared_frame)
    order_mode = str(arima_config.get("order_mode", "configured_grid"))
    if order_mode == "local_minima_lag":
        local_minima_lag = estimate_local_minima_lag(prepared_frame, arima_config)
        if local_minima_lag is None:
            fallback = int(arima_config.get("min_p_q", 1))
            return [(fallback, fallback, "local_minima_fallback")]
        local_minima_lag = max(int(arima_config.get("min_p_q", 1)), int(local_minima_lag))
        return [(local_minima_lag, local_minima_lag, "local_minima_window")]
    p_q_by_granularity = arima_config.get("p_q_values_by_granularity", {})
    if isinstance(p_q_by_granularity, dict) and granularity in p_q_by_granularity:
        pairs.extend((int(value), int(value), "configured_equal") for value in p_q_by_granularity[granularity])
    elif "p_values" in arima_config or "q_values" in arima_config:
        p_values = arima_values_for_granularity(arima_config, "p_values", granularity, [1, 2, 3])
        q_values = arima_values_for_granularity(arima_config, "q_values", granularity, p_values)
        local_minima_lag = None
        if bool(arima_config.get("include_local_minima_in_p_q_grid", False)):
            local_minima_lag = estimate_local_minima_lag(prepared_frame, arima_config)
        p_values = sorted(set(p_values))
        q_values = sorted(set(q_values))
        if bool(arima_config.get("allow_mixed_p_q", False)):
            pairs.extend((p_value, q_value, "configured_mixed") for p_value in p_values for q_value in q_values)
        else:
            shared_values = sorted(set(p_values) & set(q_values))
            pairs.extend((value, value, "configured_equal") for value in shared_values)
        if local_minima_lag is not None:
            pairs.append((int(local_minima_lag), int(local_minima_lag), "local_minima_window"))
    else:
        pairs.extend((int(value), int(value), "configured_equal") for value in arima_config.get("p_q_values", [1, 2, 3]))

    if bool(arima_config.get("include_local_minima_lag", True)):
        local_minima_lag = estimate_local_minima_lag(prepared_frame, arima_config)
        if local_minima_lag is not None:
            pairs.append((local_minima_lag, local_minima_lag, "local_minima_window"))

    min_value = int(arima_config.get("min_p_q", 1))
    deduped: dict[tuple[int, int], str] = {}
    for p_value, q_value, source in pairs:
        bounded_pair = (
            min(max_cap, max(min_value, int(p_value))),
            min(max_cap, max(min_value, int(q_value))),
        )
        deduped.setdefault(bounded_pair, source)
    return [(p_value, q_value, deduped[(p_value, q_value)]) for p_value, q_value in sorted(deduped)]


def arima_values_for_granularity(
    arima_config: dict[str, Any],
    key: str,
    granularity: str,
    default_values: list[int],
) -> list[int]:
    """Resolve p or q grid values, allowing per-granularity overrides."""
    by_granularity = arima_config.get(f"{key}_by_granularity", {})
    if isinstance(by_granularity, dict) and granularity in by_granularity:
        return [int(value) for value in by_granularity[granularity]]
    return [int(value) for value in arima_config.get(key, default_values)]


def arima_max_p_q_for_candidate(arima_config: dict[str, Any], prepared_frame: pd.DataFrame) -> int:
    configured_cap = int(arima_config.get("max_p_q_cap", 30))
    if not bool(arima_config.get("use_local_minima_as_max_p_q", False)):
        return configured_cap
    local_minima_lag = estimate_local_minima_lag(prepared_frame, arima_config)
    if local_minima_lag is None:
        return configured_cap
    return max(int(arima_config.get("min_p_q", 1)), min(configured_cap, int(local_minima_lag)))


def build_arima_planning_summary(
    candidate_specs: list[dict[str, Any]],
    arima_config: dict[str, Any],
) -> pd.DataFrame:
    rows = []
    for candidate in candidate_specs:
        prepared_frame = cast(pd.DataFrame, candidate["prepared_frame"])
        local_minima_lag = estimate_local_minima_lag(prepared_frame, arima_config)
        max_p_q = arima_max_p_q_for_candidate(arima_config, prepared_frame)
        rows.append(
            {
                "granularity": candidate["granularity"],
                "candidate_label": candidate["candidate_label"],
                "preprocessing_difference_order": int(candidate["difference_order"]),
                "local_minima_lag": local_minima_lag,
                "configured_max_p_q_cap": int(arima_config.get("max_p_q_cap", 30)),
                "resolved_max_p_q": max_p_q,
                "use_local_minima_as_max_p_q": bool(arima_config.get("use_local_minima_as_max_p_q", False)),
            }
        )
    return pd.DataFrame(rows)


def estimate_local_minima_lag(prepared_frame: pd.DataFrame, arima_config: dict[str, Any]) -> int | None:
    train_frame = prepared_frame[prepared_frame["split"] == "train"].copy()
    if train_frame.empty:
        return None
    values = pd.to_numeric(train_frame["y"], errors="coerce").dropna().reset_index(drop=True)
    if len(values.index) < 5:
        return None
    minima_positions = [
        index
        for index in range(1, len(values.index) - 1)
        if float(values.iloc[index]) <= float(values.iloc[index - 1])
        and float(values.iloc[index]) < float(values.iloc[index + 1])
    ]
    if len(minima_positions) < 2:
        return None
    distances = np.diff(minima_positions)
    statistic = str(arima_config.get("local_minima_lag_statistic", "median"))
    if statistic == "mean":
        lag = int(round(float(np.mean(distances))))
    else:
        lag = int(round(float(np.median(distances))))
    return max(1, lag)


def build_arima_candidate_fit_plan(
    candidate_specs: list[dict[str, Any]],
    arima_config: dict[str, Any],
) -> list[tuple[dict[str, Any], int, int, int, str]]:
    plan = []
    for candidate in candidate_specs:
        for p_value, d_value, q_value, source in arima_orders_for_candidate(arima_config, candidate):
            plan.append((candidate, p_value, d_value, q_value, source))
    return sorted(
        plan,
        key=lambda item: (
            arima_granularity_run_order(str(item[0]["granularity"])),
            str(item[0]["candidate_label"]),
            int(item[2]),
            int(item[1]),
            int(item[3]),
        ),
    )


def arima_granularity_run_order(granularity: str) -> int:
    """Run lighter ARIMA granularities first so raw is evaluated last."""
    order = {"1min": 0, "30s": 1, "raw": 2}
    return order.get(granularity, 99)


def build_arima_fit_plan(
    target_granularities: list[str],
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    protocol: dict[str, Any],
    arima_config: dict[str, Any],
    lookback_duration: str,
) -> list[tuple[str, int, int, int]]:
    plan = []
    for granularity in target_granularities:
        frequency = statsforecast_frequency(granularity, granularity_options, resampling_policy)
        lookback_steps = steps_for_duration(lookback_duration, frequency)
        for p_value, d_value, q_value in arima_orders_for_granularity(arima_config, granularity, lookback_steps):
            plan.append((granularity, p_value, d_value, q_value))
    return plan


def write_arima_partial_outputs(
    output_dir: Path,
    metric_rows: list[dict[str, Any]],
    forecast_frames: list[pd.DataFrame],
    write_full_forecasts: bool,
) -> None:
    if metric_rows:
        metrics = pd.DataFrame(metric_rows)
        sort_columns = [
            column
            for column in ["granularity", "candidate_label", "evaluation_mode", "d", "p", "q", "model"]
            if column in metrics.columns
        ]
        if sort_columns:
            metrics = metrics.sort_values(sort_columns).reset_index(drop=True)
        write_csv_output(metrics, output_dir / "arima_metrics.csv")
    if write_full_forecasts and forecast_frames:
        forecasts = pd.concat(forecast_frames, ignore_index=True)
        write_csv_output(forecasts, output_dir / "arima_forecasts.csv")


def build_generic_forecast_metric_row(forecast_frame: pd.DataFrame) -> dict[str, Any]:
    """Build metrics for model families that do not have ARIMA p/d/q metadata."""
    row = {
        "id_key": forecast_frame["id_key"].iloc[0],
        "granularity": forecast_frame["granularity"].iloc[0],
        "candidate_label": forecast_frame["candidate_label"].iloc[0],
        "model": forecast_frame["model"].iloc[0],
        "train_rows": int(forecast_frame["train_rows"].iloc[0]),
        "test_rows": int(forecast_frame["test_rows"].iloc[0]),
        "warning_count": int(forecast_frame.attrs.get("warning_count", 0)),
        "warnings": "; ".join(forecast_frame.attrs.get("warnings", [])),
        **forecast_metrics(forecast_frame["y"], forecast_frame["forecast"]),
    }
    return row


def exponential_smoothing_variants(smoothing_config: dict[str, Any]) -> list[dict[str, Any]]:
    variants = smoothing_config.get("variants", [])
    if not isinstance(variants, list) or not variants:
        return [
            {"name": "ses_level", "model": "simple"},
            {"name": "holt_trend", "model": "holt"},
            {"name": "auto_ets_nonseasonal", "model": "auto_ets", "ets_model": "ZZN"},
        ]
    return [dict(variant) for variant in variants if isinstance(variant, dict)]


def protocol_train_test_boundary(protocol: dict[str, Any]) -> float:
    splits = protocol["splits"]
    return float(splits["train"])


def add_forecast_metadata(
    forecast_frame: pd.DataFrame,
    id_key: str,
    granularity: str,
    model_alias: str,
    p_value: int,
    d_value: int,
    q_value: int,
    train_rows: int,
    test_rows: int,
    candidate_label: str | None = None,
) -> pd.DataFrame:
    forecast_frame["id_key"] = id_key
    forecast_frame["granularity"] = granularity
    forecast_frame["model"] = model_alias
    forecast_frame["p"] = p_value
    forecast_frame["d"] = d_value
    forecast_frame["q"] = q_value
    forecast_frame["train_rows"] = train_rows
    forecast_frame["test_rows"] = test_rows
    if candidate_label is not None:
        forecast_frame["candidate_label"] = candidate_label
    return forecast_frame


def apply_direct_forecast_output_scale(
    forecast_frame: pd.DataFrame,
    train_frame: pd.DataFrame,
    output_scale: str,
    scaling_method: str,
) -> pd.DataFrame:
    """Scale direct target-level forecasts for reporting without changing model fitting."""
    if output_scale == "original":
        scaled = forecast_frame.copy()
        scaled.attrs = dict(forecast_frame.attrs)
        scaled["forecast_output_scale"] = output_scale
        return scaled
    if output_scale != "scaled":
        raise ValueError(f"Unsupported forecast_output_scale '{output_scale}'.")

    scaler = fit_linear_scaler(train_frame["y"], scaling_method)
    scaled = forecast_frame.copy()
    scaled.attrs = dict(forecast_frame.attrs)
    scaled["y"] = apply_linear_scaler(scaled["y"], scaler)
    scaled["forecast"] = apply_linear_scaler(scaled["forecast"], scaler)
    scaled["forecast_output_scale"] = output_scale
    scaled["forecast_output_scaler"] = scaling_method
    return scaled


def write_csv_output(frame: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.name}.tmp")
    frame.to_csv(temp_path, index=False)
    temp_path.replace(output_path)


def read_existing_csv_output(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _frame_float(frame: pd.DataFrame, row_index: int, column: str) -> float:
    value = cast(Any, frame.at[row_index, column])
    if pd.isna(value):
        return float("nan")
    return float(value)

