"""Exponential smoothing model implementation.

This module is responsible for the Stage 3 ETS experiment: SES/Holt manual
alpha-beta grids, optimized StatsForecast references, rolling 3-minute
evaluation, persistence baseline, and parameter evidence artifacts.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, cast
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, Holt, SimpleExponentialSmoothingOptimized

from ...forecasting.artifacts import write_csv_output
from ..helpers import (
    granularity_run_order,
    build_candidate_train_test_frames,
    build_generic_forecast_metric_row,
    build_rolling_persistence_baseline,
    contiguous_history_at,
    build_univariate_preparation_candidates,
    format_duration,
    index_forecast_observations,
    reconstruct_neuralforecast_path,
    rolling_max_windows_for_granularity,
    rolling_target_positions,
    select_configured_candidate_specs,
)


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
    step = pd.to_timedelta(str(candidate["frequency"]))
    observations = pd.concat([train_frame, test_frame], ignore_index=True)
    indexed_observations = index_forecast_observations(candidate)
    for target_position in target_positions:
        target_date = pd.Timestamp(test_frame["ds"].iloc[target_position])
        cutoff_date = target_date - horizon_steps * step
        history_frame = contiguous_history_at(observations, cutoff_date, step)
        if len(history_frame) <= 1:
            continue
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
            indexed_observations=indexed_observations,
        )
        records.append({"issued_at": cutoff_date, "ds": target_date, "y": actual_value, "forecast": forecast_value})

    evaluated = pd.DataFrame(records, columns=["issued_at", "ds", "y", "forecast"])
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
    selected_variant = smoothing_config.get("experiment_variant")
    plan = [
        (candidate, variant) for candidate in candidate_specs for variant in variants
        if selected_variant is None or variant["name"] == selected_variant
    ]
    if selected_variant is not None and len(plan) != 1:
        raise ValueError("An ETS experiment requires exactly one available fit.")
    return sorted(
        plan,
        key=lambda item: (
            granularity_run_order(str(item[0]["granularity"])),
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

def exponential_smoothing_variants(smoothing_config: dict[str, Any]) -> list[dict[str, Any]]:
    variants = smoothing_config.get("variants", [])
    if not isinstance(variants, list) or not variants:
        return [
            {"name": "ses_level", "model": "simple"},
            {"name": "holt_trend", "model": "holt"},
            {"name": "auto_ets_nonseasonal", "model": "auto_ets", "ets_model": "ZZN"},
        ]
    return [dict(variant) for variant in variants if isinstance(variant, dict)]
