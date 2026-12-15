from __future__ import annotations

import warnings
from hashlib import sha256
from datetime import timedelta
from multiprocessing import get_context
from multiprocessing.queues import Queue
from pathlib import Path
from queue import Empty
from time import perf_counter
from typing import Any, cast

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import ARIMA

from ..helpers import (
    _frame_float,
    actual_values_for_output_scale,
    add_forecast_metadata,
    build_candidate_train_test_frames,
    build_forecast_metric_row,
    build_inverse_windows_for_dates,
    build_rolling_persistence_baseline,
    contiguous_history_at,
    build_univariate_preparation_candidates,
    format_duration,
    output_reconstructed_scaled_value,
    read_existing_csv_output,
    index_forecast_observations,
    reconstruct_neuralforecast_path,
    rolling_max_windows_for_granularity,
    rolling_target_positions,
    scale_original_value,
    scaled_or_original_values,
    select_configured_candidate_specs,
    statsforecast_frequency,
    steps_for_duration,
    write_csv_output,
)

from ..helpers import granularity_run_order as arima_granularity_run_order


"""Univariate ARIMA grid search and rolling-horizon evaluation."""

ARIMA_RESULT_KEY = ["candidate_label", "model", "evaluation_mode"]


def load_arima_checkpoint(
    output_dir: Path,
    run_signature: str,
    write_full_forecasts: bool,
    *,
    include_persistence: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = read_existing_csv_output(output_dir / "arima_metrics.csv")
    if metrics.empty or not {"evaluation_signature", "fit_status", *ARIMA_RESULT_KEY}.issubset(metrics.columns):
        return pd.DataFrame(), pd.DataFrame()
    if not metrics["evaluation_signature"].eq(run_signature).all():
        return pd.DataFrame(), pd.DataFrame()

    metrics = metrics.loc[metrics["fit_status"].eq("scored")].drop_duplicates(ARIMA_RESULT_KEY, keep="last")
    forecasts = pd.DataFrame()
    if write_full_forecasts:
        forecasts = read_existing_csv_output(output_dir / "arima_forecasts.csv")
        if forecasts.empty or not {"ds", *ARIMA_RESULT_KEY}.issubset(forecasts.columns):
            return pd.DataFrame(), pd.DataFrame()
        forecasts = forecasts.drop_duplicates([*ARIMA_RESULT_KEY, "ds"], keep="last")
        # A metrics row from an older interrupted write may have no matching forecasts yet.
        metrics = metrics.merge(forecasts[ARIMA_RESULT_KEY].drop_duplicates(), on=ARIMA_RESULT_KEY)

    if include_persistence:
        baseline = metrics["model"].eq("Persistence_rolling_horizon")
        missing_baseline = ~metrics["candidate_label"].isin(metrics.loc[baseline, "candidate_label"])
        # If a legacy write stopped between the fit and its baseline, retry one fit for that candidate.
        incomplete = metrics.loc[missing_baseline & metrics["evaluation_mode"].eq("rolling_horizon")]
        metrics = metrics.drop(index=incomplete.drop_duplicates("candidate_label").index)

    if write_full_forecasts:
        forecasts = forecasts.merge(metrics[ARIMA_RESULT_KEY], on=ARIMA_RESULT_KEY, validate="many_to_one")
    return metrics, forecasts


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
    # Resume only a grid scored with the same data, settings and causal evaluation revision.
    signature = sha256(repr((2, arima_config, output_scale, write_full_forecasts)).encode())
    for candidate in candidate_specs:
        signature.update(repr((candidate["candidate_label"], candidate["horizon_steps"], candidate["scaler_row"])).encode())
        signature.update(pd.util.hash_pandas_object(candidate["prepared_frame"], index=False).to_numpy().tobytes())
    run_signature = signature.hexdigest()
    persistence_baseline_candidates: set[str] = set()
    resumed_keys: set[tuple[str, str, str]] = set()
    if arima_config.get("resume_existing_outputs", False):
        existing_metrics, existing_forecasts = load_arima_checkpoint(
            output_dir, run_signature, write_full_forecasts,
            include_persistence=bool(arima_config.get("include_persistence_baseline", False)),
        )
        if not existing_metrics.empty:
            metric_rows.extend(existing_metrics.to_dict("records"))
            baseline = existing_metrics["model"].eq("Persistence_rolling_horizon")
            persistence_baseline_candidates.update(existing_metrics.loc[baseline, "candidate_label"])
            resumed_keys.update(existing_metrics.loc[~baseline, ARIMA_RESULT_KEY].itertuples(index=False, name=None))
            print(f"[ARIMA] Reusing {len(resumed_keys)} completed fits.", flush=True)
        if not existing_forecasts.empty:
            forecast_frames.append(existing_forecasts)
    arima_planning_summary = build_arima_planning_summary(candidate_specs, arima_config)
    if not arima_planning_summary.empty:
        write_csv_output(arima_planning_summary, output_dir / "arima_planning_summary.csv")
    arima_plan = build_arima_candidate_fit_plan(candidate_specs, arima_config)
    evaluation_modes = arima_evaluation_modes(arima_config)
    total_models = len(arima_plan) * len(evaluation_modes)
    completed_models = 0
    reused_models = 0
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
            if (candidate_label, model_alias, evaluation_mode) in resumed_keys:
                completed_models += 1
                reused_models += 1
                continue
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
                average_seconds = elapsed_seconds / (completed_models - reused_models)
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
                write_arima_partial_outputs(output_dir, metric_rows, forecast_frames, write_full_forecasts, run_signature)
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
            average_seconds = elapsed_seconds / (completed_models - reused_models)
            remaining_seconds = max(total_models - completed_models, 0) * average_seconds
            print(
                f"[ARIMA] Finished {completed_models}/{total_models}: "
                f"{model_alias} mode={evaluation_mode} MAE={metric_row['mae']:.4f} RMSE={metric_row['rmse']:.4f} "
                f"R2={metric_row.get('r2', np.nan):.4f} | "
                f"elapsed={format_duration(elapsed_seconds)} avg/model={format_duration(average_seconds)} "
                f"ETA={format_duration(remaining_seconds)}",
                flush=True,
            )
            write_arima_partial_outputs(output_dir, metric_rows, forecast_frames, write_full_forecasts, run_signature)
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
                write_arima_partial_outputs(output_dir, metric_rows, forecast_frames, write_full_forecasts, run_signature)

    if not metric_rows:
        return {
            "arima_forecasts": pd.DataFrame(columns=["ds", "y", "forecast"]),
            "arima_metrics": pd.DataFrame(columns=["granularity", "candidate_label", "model", "mae", "rmse", "r2"]),
        }

    forecasts = pd.concat(forecast_frames, ignore_index=True) if forecast_frames else pd.DataFrame()
    metrics = pd.DataFrame(metric_rows).assign(evaluation_signature=run_signature)
    sort_columns = [
        column
        for column in ["granularity", "candidate_label", "evaluation_mode", "d", "p", "q", "model"]
        if column in metrics.columns
    ]
    if sort_columns:
        metrics = metrics.sort_values(sort_columns).reset_index(drop=True)
    write_arima_partial_outputs(output_dir, metric_rows, forecast_frames, write_full_forecasts, run_signature)
    print(
        f"[ARIMA] Completed fixed-order grid: {len(metrics)} scored fits "
        f"in {format_duration(perf_counter() - run_started)}.",
        flush=True,
    )
    return {"arima_forecasts": forecasts, "arima_metrics": metrics}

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
    step = pd.to_timedelta(str(candidate["frequency"]))
    observations = pd.concat([train_frame, test_frame], ignore_index=True)
    indexed_observations = index_forecast_observations(candidate)
    for target_position in target_positions:
        target_date = pd.Timestamp(test_frame["ds"].iloc[target_position])
        cutoff_date = target_date - horizon_steps * step
        history_frame = contiguous_history_at(observations, cutoff_date, step)
        if len(history_frame) <= max(p_value, q_value, d_value, 1):
            continue
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            forecast_path = cast(pd.DataFrame, forecast_engine.forecast(df=history_frame, h=horizon_steps))
        warning_messages.update(str(item.message) for item in caught_warnings)
        expected = pd.date_range(cutoff_date + step, periods=horizon_steps, freq=step)
        if not pd.DatetimeIndex(forecast_path["ds"]).equals(expected):
            continue
        predicted_model_values = forecast_path[model_alias].reset_index(drop=True)
        forecast_value, actual_value = reconstruct_neuralforecast_path(
            predicted_model_values=predicted_model_values,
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
    selected_order = arima_config.get("experiment_order")
    plan = []
    for candidate in candidate_specs:
        for p_value, d_value, q_value, source in arima_orders_for_candidate(arima_config, candidate):
            if selected_order is None or [p_value, d_value, q_value] == selected_order:
                plan.append((candidate, p_value, d_value, q_value, source))
    if selected_order is not None and len(plan) != 1:
        raise ValueError("An ARIMA experiment requires exactly one available fit.")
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
    run_signature: str,
) -> None:
    if write_full_forecasts and forecast_frames:
        forecasts = pd.concat(forecast_frames, ignore_index=True)
        write_csv_output(forecasts, output_dir / "arima_forecasts.csv")
    # Publish metrics last so a saved fit has its requested forecasts already on disk.
    if metric_rows:
        metrics = pd.DataFrame(metric_rows).assign(evaluation_signature=run_signature)
        sort_columns = [
            column
            for column in ["granularity", "candidate_label", "evaluation_mode", "d", "p", "q", "model"]
            if column in metrics.columns
        ]
        if sort_columns:
            metrics = metrics.sort_values(sort_columns).reset_index(drop=True)
        write_csv_output(metrics, output_dir / "arima_metrics.csv")
