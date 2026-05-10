from __future__ import annotations

"""Shared forecasting helpers.

This module intentionally contains cross-model plumbing only: candidate
preparation, train/test window construction, scaling reconstruction, metric
rows, and durable CSV writes. Model-specific decisions belong in the family
modules (`mlp`, `lstm`, `arimax`, `ets`) so reviewers can inspect one modeling
approach without reading every other approach.
"""

import warnings
from queue import Empty
from multiprocessing import get_context
from multiprocessing.queues import Queue
from datetime import timedelta
from pathlib import Path
from time import perf_counter
from typing import Any, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from neuralforecast import NeuralForecast
from neuralforecast.models import LSTM as NeuralForecastLSTM
from neuralforecast.models import MLP as NeuralForecastMLP
from scipy.optimize import minimize_scalar
from statsforecast import StatsForecast
from statsforecast.models import ARIMA, AutoETS, Holt, SimpleExponentialSmoothingOptimized

try:
    from preprocessing.exploration import build_forecast_metric_row, forecast_metrics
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
        apply_standard_scaler,
        build_forecasting_frame,
        change_granularity,
        fit_linear_scaler,
        fit_standard_scaler,
        infer_exogenous_columns,
        split_train_test,
        standardize_columns,
        statsforecast_frequency,
        steps_for_duration,
    )
except ImportError:  # pragma: no cover - package import path
    from ..preprocessing.exploration import build_forecast_metric_row, forecast_metrics
    from ..plots import (
        write_mlp_training_diagnostic_plots,
        write_stage3_arima_review,
        write_stage3_exponential_smoothing_review,
        write_test_comparison_metric_plots,
        write_test_comparison_plots,
        write_univariate_comparison_plots,
    )
    from ..preprocessing import (
        Scaler,
        apply_linear_scaler,
        apply_standard_scaler,
        build_forecasting_frame,
        change_granularity,
        fit_linear_scaler,
        fit_standard_scaler,
        infer_exogenous_columns,
        split_train_test,
        standardize_columns,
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
    candidate_settings = mlp_config.get("candidate_settings", {})
    candidate_label = str(candidate.get("candidate_label", ""))
    if isinstance(candidate_settings, dict) and candidate_label in candidate_settings:
        return dict(candidate_settings[candidate_label])
    return {}

def arima_granularity_run_order(granularity: str) -> int:
    order = {"1min": 0, "30s": 1, "raw": 2}
    return order.get(granularity, 99)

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


__all__ = [
    "WindowBundle",
    "build_univariate_preparation_candidates",
    "select_configured_candidate_specs",
    "candidate_selection_key",
    "learning_rates_for_candidate",
    "mlp_candidate_settings",
    "arima_granularity_run_order",
    "add_scaled_target",
    "build_split_first_granularity_frame",
    "resampling_policy_with_fixed_origin",
    "aggregate_forecasting_split",
    "build_pre_aggregation_scaling_summary",
    "build_transformed_mlp_frame",
    "apply_train_only_smoothing",
    "build_prepared_windows",
    "build_training_history_frame",
    "build_loss_history_frame",
    "build_training_summary_frame",
    "reconstruct_neuralforecast_path",
    "build_inverse_windows_for_dates",
    "reconstruct_prepared_predictions",
    "inverse_prepared_predictions",
    "actual_values_for_output_scale",
    "output_value_for_scale",
    "output_reconstructed_scaled_value",
    "scaled_or_original_values",
    "inverse_scale_values",
    "inverse_scale_value",
    "scale_original_values",
    "scale_original_value",
    "format_learning_rate_alias",
    "limit_sequence",
    "format_duration",
    "build_candidate_label",
    "smoothing_windows_for_granularity",
    "transform_name_for_order",
    "rolling_target_positions",
    "rolling_max_windows_for_granularity",
    "build_rolling_persistence_baseline",
    "build_candidate_train_test_frames",
    "build_generic_forecast_metric_row",
    "protocol_train_test_boundary",
    "add_forecast_metadata",
    "apply_direct_forecast_output_scale",
    "write_csv_output",
    "read_existing_csv_output",
    "_frame_float",
    "warnings",
    "Empty",
    "get_context",
    "Queue",
    "timedelta",
    "Path",
    "perf_counter",
    "Any",
    "TypedDict",
    "cast",
    "np",
    "pd",
    "NeuralForecast",
    "NeuralForecastLSTM",
    "NeuralForecastMLP",
    "minimize_scalar",
    "StatsForecast",
    "ARIMA",
    "AutoETS",
    "Holt",
    "SimpleExponentialSmoothingOptimized",
    "build_forecast_metric_row",
    "forecast_metrics",
    "Scaler",
    "apply_linear_scaler",
    "apply_standard_scaler",
    "build_forecasting_frame",
    "change_granularity",
    "fit_linear_scaler",
    "fit_standard_scaler",
    "infer_exogenous_columns",
    "split_train_test",
    "standardize_columns",
    "statsforecast_frequency",
    "steps_for_duration",
]
