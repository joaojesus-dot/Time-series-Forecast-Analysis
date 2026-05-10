from __future__ import annotations

import warnings
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import ARIMA

from ..helpers import *  # noqa: F403
from ..lstm import configured_multivariate_feature_sets, ensure_feature_set_granularity_dataset

try:
    from preprocessing import apply_standard_scaler, fit_standard_scaler, infer_exogenous_columns
except ImportError:  # pragma: no cover - package import path
    from ...preprocessing import apply_standard_scaler, fit_standard_scaler, infer_exogenous_columns

"""Stage 4 ARIMAX fitting and artifact writing."""

from .arima import parse_arima_order

try:
    from plots.stage_4_arimax import build_arimax_top_models, read_optional_csv, write_stage4_arimax_plots
except ImportError:  # pragma: no cover - package import path
    from ...plots.stage_4_arimax import build_arimax_top_models, read_optional_csv, write_stage4_arimax_plots

def build_multivariate_arimax_candidates(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    forecasting_policy: dict[str, Any],
    analysis_policy: dict[str, Any],
    derived_data_dir: Path,
    timestamp_column: str,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Build Stage 4 ARIMAX candidates with shifted historical exogenous regressors."""
    protocol = dict(forecasting_policy["experimental_protocol"])
    protocol["target_granularities"] = list(analysis_policy.get("target_granularities", ["1min"]))
    protocol["differentiation_orders"] = sorted(
        {
            int(candidate.get("difference_order", 1))
            for candidate in analysis_policy.get("selected_candidate_combinations", [])
            if isinstance(candidate, dict)
        }
        or {1}
    )
    base_candidates, _scaling_summary, _window_summary = build_univariate_preparation_candidates(
        datasets=datasets,
        target_column=target_column,
        target_granularities=list(protocol["target_granularities"]),
        granularity_options=granularity_options,
        resampling_policy=resampling_policy,
        protocol=protocol,
        timestamp_column=timestamp_column,
    )
    selection_config = {
        "use_selected_candidate_combinations": bool(analysis_policy.get("use_selected_candidate_combinations", False)),
        "selected_candidate_combinations": analysis_policy.get("selected_candidate_combinations", []),
    }
    base_candidates = select_configured_candidate_specs(base_candidates, selection_config)
    arimax_candidates: list[dict[str, Any]] = []
    feature_set_rows = []
    for base_candidate in base_candidates:
        granularity = str(base_candidate["granularity"])
        for feature_set in configured_multivariate_feature_sets(analysis_policy):
            feature_frame = ensure_feature_set_granularity_dataset(
                datasets=datasets,
                derived_data_dir=derived_data_dir,
                feature_set=feature_set,
                granularity=granularity,
                granularity_options=granularity_options,
                resampling_policy=resampling_policy,
                timestamp_column=timestamp_column,
            )
            candidate = attach_shifted_arimax_exogenous_features(
                candidate=base_candidate,
                feature_frame=feature_frame,
                feature_set=feature_set,
                target_column=target_column,
                timestamp_column=timestamp_column,
                standardize_exogenous=bool(analysis_policy.get("standardize_exogenous", True)),
            )
            arimax_candidates.append(candidate)
            feature_set_rows.append(
                {
                    "feature_set": feature_set,
                    "candidate_label": candidate["candidate_label"],
                    "target_candidate": base_candidate["candidate_label"],
                    "granularity": granularity,
                    "exogenous_timing": "historical_shifted",
                    "exogenous_shift_steps": int(candidate["horizon_steps"]),
                    "exogenous_count": len(candidate["exogenous_columns"]),
                    "exogenous_columns": ", ".join(candidate["exogenous_columns"]),
                    "train_rows": int((candidate["prepared_frame"]["split"] == "train").sum()),
                    "test_rows": int((candidate["prepared_frame"]["split"] == "test").sum()),
                }
            )
    return arimax_candidates, pd.DataFrame(feature_set_rows)

def attach_shifted_arimax_exogenous_features(
    candidate: dict[str, Any],
    feature_frame: pd.DataFrame,
    feature_set: str,
    target_column: str,
    timestamp_column: str,
    standardize_exogenous: bool,
) -> dict[str, Any]:
    """Attach `X(t-h)` regressors to target row `t` so ARIMAX avoids future-X leakage."""
    exogenous_columns = infer_exogenous_columns(feature_frame, target_column, timestamp_column)
    exog = feature_frame[[timestamp_column, *exogenous_columns]].copy()
    exog[timestamp_column] = pd.to_datetime(exog[timestamp_column], errors="coerce")
    for column in exogenous_columns:
        exog[column] = pd.to_numeric(exog[column], errors="coerce")
    exog = exog.dropna(subset=[timestamp_column, *exogenous_columns]).rename(columns={timestamp_column: "ds"})

    prepared = cast(pd.DataFrame, candidate["prepared_frame"]).merge(exog, on="ds", how="inner")
    if standardize_exogenous:
        train_mask = prepared["split"] == "train"
        for column in exogenous_columns:
            scaler = fit_standard_scaler(prepared.loc[train_mask, column])
            prepared[column] = apply_standard_scaler(prepared[column], scaler)
    horizon_steps = int(candidate["horizon_steps"])
    for column in exogenous_columns:
        prepared[column] = prepared[column].shift(horizon_steps)

    enriched = dict(candidate)
    enriched["prepared_frame"] = prepared.dropna(subset=exogenous_columns).reset_index(drop=True)
    enriched["feature_set"] = feature_set
    enriched["base_candidate_label"] = str(candidate["candidate_label"])
    enriched["candidate_label"] = f"{candidate['candidate_label']}_{feature_set}"
    enriched["exogenous_columns"] = exogenous_columns
    enriched["exogenous_timing"] = "historical_shifted"
    enriched["exogenous_shift_steps"] = horizon_steps
    return enriched

def arimax_orders_for_feature_set(arimax_config: dict[str, Any], feature_set: str) -> list[tuple[int, int, int]]:
    grids = arimax_config.get("grids_by_feature_set", {})
    if not isinstance(grids, dict) or feature_set not in grids:
        raise ValueError(f"Missing ARIMAX grid for feature set '{feature_set}'.")
    grid = grids[feature_set]
    p_values = [int(value) for value in grid.get("p_values", [])]
    d_values = [int(value) for value in grid.get("d_values", [0])]
    q_values = [int(value) for value in grid.get("q_values", [])]
    return [(p, d, q) for p in p_values for d in d_values for q in q_values]

def build_arimax_candidate_fit_plan(
    candidates: list[dict[str, Any]],
    arimax_config: dict[str, Any],
) -> list[tuple[dict[str, Any], tuple[int, int, int]]]:
    return [
        (candidate, order)
        for candidate in candidates
        for order in arimax_orders_for_feature_set(arimax_config, str(candidate["feature_set"]))
    ]

def build_arimax_planning_summary(
    candidates: list[dict[str, Any]],
    arimax_config: dict[str, Any],
    analysis_policy: dict[str, Any],
) -> pd.DataFrame:
    rows = []
    for candidate in candidates:
        orders = arimax_orders_for_feature_set(arimax_config, str(candidate["feature_set"]))
        rows.append(
            {
                "feature_set": candidate["feature_set"],
                "candidate_label": candidate["candidate_label"],
                "base_candidate_label": candidate["base_candidate_label"],
                "granularity": candidate["granularity"],
                "exogenous_timing": "historical_shifted",
                "exogenous_shift_steps": int(candidate["exogenous_shift_steps"]),
                "exogenous_count": len(candidate["exogenous_columns"]),
                "rolling_max_windows": rolling_max_windows_for_arimax(analysis_policy),
                "order_count": len(orders),
                "orders": "; ".join(f"({p},{d},{q})" for p, d, q in orders),
            }
        )
    return pd.DataFrame(rows)

def rolling_max_windows_for_arimax(analysis_policy: dict[str, Any]) -> int:
    return int(analysis_policy.get("rolling_max_windows", 120))

def build_arimax_model_frame(candidate: dict[str, Any]) -> pd.DataFrame:
    prepared = cast(pd.DataFrame, candidate["prepared_frame"]).copy()
    exogenous_columns = list(candidate["exogenous_columns"])
    model_frame = prepared.dropna(subset=["model_series", *exogenous_columns]).copy()
    model_frame["y"] = pd.to_numeric(model_frame["model_series"], errors="coerce")
    model_frame["unique_id"] = str(candidate["candidate_label"])
    return model_frame.dropna(subset=["y", *exogenous_columns]).reset_index(drop=True)

def forecast_arimax_rolling_candidate(
    candidate: dict[str, Any],
    order: tuple[int, int, int],
    model_alias: str,
    arimax_config: dict[str, Any],
    analysis_policy: dict[str, Any],
    output_scale: str,
) -> pd.DataFrame:
    """Fit rolling ARIMAX forecasts for selected target dates using historical shifted X."""
    model_frame = build_arimax_model_frame(candidate)
    test_frame = model_frame[model_frame["split"] == "test"].copy()
    target_rows = test_frame.tail(rolling_max_windows_for_arimax(analysis_policy))
    exogenous_columns = list(candidate["exogenous_columns"])
    records = []
    warnings_seen: list[str] = []
    p_value, d_value, q_value = order
    seasonal_order = tuple(int(value) for value in arimax_config.get("seasonal_order", [0, 0, 0]))
    for target_row in target_rows.itertuples(index=False):
        target_date = pd.Timestamp(getattr(target_row, "ds"))
        cutoff_date = target_date - pd.to_timedelta(str(candidate["frequency"])) * int(candidate["horizon_steps"])
        history = model_frame[model_frame["ds"] <= cutoff_date][["unique_id", "ds", "y", *exogenous_columns]].copy()
        future_x = model_frame[
            (model_frame["ds"] > cutoff_date) & (model_frame["ds"] <= target_date)
        ][["unique_id", "ds", *exogenous_columns]].copy()
        if history.empty or len(future_x.index) < int(candidate["horizon_steps"]):
            continue
        model = ARIMA(
            order=order,
            season_length=int(arimax_config.get("season_length", 1)),
            seasonal_order=seasonal_order,
            include_mean=d_value == 0,
            include_drift=d_value == 1,
            method=str(arimax_config.get("method", "CSS-ML")),
            alias=model_alias,
        )
        forecast_engine = StatsForecast(models=[model], freq=str(candidate["frequency"]), n_jobs=1)
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            forecast = forecast_engine.forecast(
                df=history,
                h=int(candidate["horizon_steps"]),
                X_df=future_x,
            )
        warnings_seen.extend(str(item.message) for item in caught_warnings)
        forecast_row = forecast[forecast["ds"] == target_date]
        if forecast_row.empty:
            continue
        records.append({"ds": target_date, "forecast": float(forecast_row[model_alias].iloc[0])})

    raw_forecast = pd.DataFrame(records)
    if raw_forecast.empty:
        return pd.DataFrame(columns=["ds", "y", "forecast"])
    reconstructed = reconstruct_arimax_forecast(raw_forecast, candidate, output_scale)
    reconstructed["model"] = model_alias
    reconstructed["feature_set"] = candidate["feature_set"]
    reconstructed["candidate_label"] = candidate["candidate_label"]
    reconstructed["base_candidate_label"] = candidate["base_candidate_label"]
    reconstructed["granularity"] = candidate["granularity"]
    reconstructed["p"] = p_value
    reconstructed["d"] = d_value
    reconstructed["q"] = q_value
    reconstructed["evaluation_mode"] = "rolling_horizon"
    reconstructed["exogenous_timing"] = "historical_shifted"
    reconstructed["hist_exog_count"] = len(exogenous_columns)
    reconstructed["hist_exog_list"] = ", ".join(exogenous_columns)
    reconstructed["forecast_output_scale"] = output_scale
    reconstructed.attrs["warning_count"] = len(warnings_seen)
    reconstructed.attrs["warnings"] = sorted(set(warnings_seen))
    return reconstructed

def reconstruct_arimax_forecast(
    forecast_frame: pd.DataFrame,
    candidate: dict[str, Any],
    output_scale: str,
) -> pd.DataFrame:
    prepared_frame = cast(pd.DataFrame, candidate["prepared_frame"]).reset_index(drop=True)
    split_windows = build_inverse_windows_for_dates(prepared_frame, forecast_frame["ds"])
    forecast_values = reconstruct_prepared_predictions(
        forecast_frame["forecast"].reset_index(drop=True),
        split_windows,
        cast(dict[str, Any], candidate["scaler_row"]),
        int(candidate["difference_order"]),
        output_scale=output_scale,
    )
    actual_values = actual_values_for_output_scale(
        split_windows,
        cast(dict[str, Any], candidate["scaler_row"]),
        output_scale,
    )
    return pd.DataFrame(
        {
            "ds": forecast_frame["ds"].reset_index(drop=True),
            "y": actual_values.reset_index(drop=True),
            "forecast": forecast_values.reset_index(drop=True),
        }
    )

def build_arimax_persistence_baseline(
    candidate: dict[str, Any],
    analysis_policy: dict[str, Any],
    output_scale: str,
) -> pd.DataFrame:
    model_frame = build_arimax_model_frame(candidate)
    target_dates = model_frame[model_frame["split"] == "test"]["ds"].tail(rolling_max_windows_for_arimax(analysis_policy))
    frame = build_rolling_persistence_baseline(
        prepared_frame=cast(pd.DataFrame, candidate["prepared_frame"]),
        candidate=candidate,
        target_dates=target_dates,
        output_scale=output_scale,
        model_alias="Persistence_rolling_horizon",
    )
    frame["model"] = "Persistence_rolling_horizon"
    frame["feature_set"] = candidate["feature_set"]
    frame["candidate_label"] = candidate["candidate_label"]
    frame["base_candidate_label"] = candidate["base_candidate_label"]
    frame["granularity"] = candidate["granularity"]
    frame["p"] = 0
    frame["d"] = 0
    frame["q"] = 0
    frame["evaluation_mode"] = "rolling_horizon"
    frame["exogenous_timing"] = "persistence_baseline"
    frame["hist_exog_count"] = 0
    frame["hist_exog_list"] = ""
    frame["forecast_output_scale"] = output_scale
    return frame

def build_arimax_metric_row(
    forecast_frame: pd.DataFrame,
    candidate: dict[str, Any],
    model_alias: str,
    extra: dict[str, Any],
) -> dict[str, Any]:
    metrics = forecast_metrics(forecast_frame["y"], forecast_frame["forecast"])
    p_value = int(extra.get("p", forecast_frame.get("p", pd.Series([0])).iloc[0]))
    d_value = int(extra.get("d", forecast_frame.get("d", pd.Series([0])).iloc[0]))
    q_value = int(extra.get("q", forecast_frame.get("q", pd.Series([0])).iloc[0]))
    return {
        "model": model_alias,
        "split": "test",
        "feature_set": candidate["feature_set"],
        "candidate_label": candidate["candidate_label"],
        "base_candidate_label": candidate["base_candidate_label"],
        "granularity": candidate["granularity"],
        "p": p_value,
        "d": d_value,
        "q": q_value,
        "difference_order": int(candidate["difference_order"]),
        "transform_name": candidate["transform_name"],
        "training_smoothing_window": candidate["training_smoothing_window"],
        "evaluation_mode": "rolling_horizon",
        "exogenous_timing": str(forecast_frame.get("exogenous_timing", pd.Series(["historical_shifted"])).iloc[0]),
        "exogenous_shift_steps": int(candidate.get("exogenous_shift_steps", candidate["horizon_steps"])),
        "hist_exog_count": int(forecast_frame.get("hist_exog_count", pd.Series([len(candidate["exogenous_columns"])])).iloc[0]),
        "hist_exog_list": str(
            forecast_frame.get("hist_exog_list", pd.Series([", ".join(candidate["exogenous_columns"])])).iloc[0]
        ),
        "rolling_windows": len(forecast_frame.index),
        "horizon_steps": int(candidate["horizon_steps"]),
        "rolling_horizon_steps": int(candidate["horizon_steps"]),
        "forecast_output_scale": str(forecast_frame.get("forecast_output_scale", pd.Series(["scaled"])).iloc[0]),
        "fit_status": str(extra.get("fit_status", "scored")),
        "fit_seconds": float(extra.get("fit_seconds", 0.0)),
        "warning_count": int(forecast_frame.attrs.get("warning_count", 0)),
        "warnings": "; ".join(forecast_frame.attrs.get("warnings", [])),
        **metrics,
    }

def build_arimax_failed_metric_row(
    candidate: dict[str, Any],
    model_alias: str,
    order: tuple[int, int, int],
    fit_seconds: float,
    exc: Exception,
    output_scale: str,
) -> dict[str, Any]:
    p_value, d_value, q_value = order
    return {
        "model": model_alias,
        "split": "test",
        "feature_set": candidate["feature_set"],
        "candidate_label": candidate["candidate_label"],
        "base_candidate_label": candidate["base_candidate_label"],
        "granularity": candidate["granularity"],
        "p": p_value,
        "d": d_value,
        "q": q_value,
        "difference_order": int(candidate["difference_order"]),
        "transform_name": candidate["transform_name"],
        "training_smoothing_window": candidate["training_smoothing_window"],
        "evaluation_mode": "rolling_horizon",
        "exogenous_timing": "historical_shifted",
        "exogenous_shift_steps": int(candidate.get("exogenous_shift_steps", candidate["horizon_steps"])),
        "hist_exog_count": len(candidate["exogenous_columns"]),
        "hist_exog_list": ", ".join(candidate["exogenous_columns"]),
        "rolling_windows": 0,
        "horizon_steps": int(candidate["horizon_steps"]),
        "rolling_horizon_steps": int(candidate["horizon_steps"]),
        "forecast_output_scale": output_scale,
        "fit_status": "failed",
        "fit_seconds": fit_seconds,
        "warning_count": 1,
        "warnings": f"{type(exc).__name__}: {exc}",
        "mae": np.nan,
        "rmse": np.nan,
        "mape": np.nan,
        "smape": np.nan,
        "bias": np.nan,
        "r2": np.nan,
    }

def arimax_fit_key(
    candidate: dict[str, Any],
    model_alias: str,
    order: tuple[int, int, int] | None,
) -> tuple[str, str, str, int, int, int]:
    if order is None:
        return (str(candidate["feature_set"]), str(candidate["candidate_label"]), model_alias, 0, 0, 0)
    p_value, d_value, q_value = order
    return (
        str(candidate["feature_set"]),
        str(candidate["candidate_label"]),
        model_alias,
        int(p_value),
        int(d_value),
        int(q_value),
    )

def arimax_completed_keys(metrics: pd.DataFrame) -> set[tuple[str, str, str, int, int, int]]:
    if metrics.empty:
        return set()
    keys = set()
    for row in metrics.to_dict("records"):
        if str(row.get("fit_status", "scored")) != "scored":
            continue
        keys.add(
            (
                str(row.get("feature_set", "")),
                str(row.get("candidate_label", "")),
                str(row.get("model", "")),
                int(row.get("p", 0)),
                int(row.get("d", 0)),
                int(row.get("q", 0)),
            )
        )
    return keys

def write_arimax_partial_outputs(
    output_dir: Path,
    metric_rows: list[dict[str, Any]],
    forecast_frames: list[pd.DataFrame],
    write_full_forecasts: bool,
) -> None:
    metrics = pd.DataFrame(metric_rows)
    if not metrics.empty:
        metrics = metrics.drop_duplicates(subset=["feature_set", "candidate_label", "model", "p", "d", "q"], keep="last")
        write_csv_output(metrics, output_dir / "arimax_metrics.csv")
    if write_full_forecasts and forecast_frames:
        forecasts = pd.concat(forecast_frames, ignore_index=True)
        forecasts = forecasts.drop_duplicates(subset=["feature_set", "candidate_label", "model", "ds"], keep="last")
        write_csv_output(forecasts, output_dir / "arimax_forecasts.csv")

def run_arimax_forecasts(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    target_granularities: list[str],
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
    """Evaluate Stage 4 ARIMAX with shifted historical exogenous regressors."""
    del reports_dir
    arimax_config = analysis_policy.get("arimax", {})
    if bool(arimax_config.get("enabled", False)):
        return run_stage4_arimax_forecasts(
            datasets=datasets,
            target_column=target_column,
            granularity_options=granularity_options,
            resampling_policy=resampling_policy,
            forecasting_policy=forecasting_policy,
            analysis_policy=analysis_policy,
            arimax_config=arimax_config,
            output_dir=output_dir,
            plots_dir=plots_dir,
            derived_data_dir=derived_data_dir,
            timestamp_column=timestamp_column,
        )

    return run_legacy_arimax_forecasts(
        datasets=datasets,
        target_column=target_column,
        target_granularities=target_granularities,
        granularity_options=granularity_options,
        resampling_policy=resampling_policy,
        forecasting_policy=forecasting_policy,
        analysis_policy=analysis_policy,
        output_dir=output_dir,
        timestamp_column=timestamp_column,
    )

def run_stage4_arimax_forecasts(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    forecasting_policy: dict[str, Any],
    analysis_policy: dict[str, Any],
    arimax_config: dict[str, Any],
    output_dir: Path,
    plots_dir: Path,
    derived_data_dir: Path,
    timestamp_column: str,
) -> dict[str, pd.DataFrame]:
    """Run the official Stage 4 ARIMAX grid with leakage-safe historical X."""
    output_scale = str(forecasting_policy.get("univariate", {}).get("forecast_output_scale", "scaled"))
    candidates, feature_sets = build_multivariate_arimax_candidates(
        datasets=datasets,
        target_column=target_column,
        granularity_options=granularity_options,
        resampling_policy=resampling_policy,
        forecasting_policy=forecasting_policy,
        analysis_policy=analysis_policy,
        derived_data_dir=derived_data_dir,
        timestamp_column=timestamp_column,
    )
    planning_summary = build_arimax_planning_summary(candidates, arimax_config, analysis_policy)
    write_csv_output(feature_sets, output_dir / "arimax_feature_sets.csv")
    write_csv_output(planning_summary, output_dir / "arimax_planning_summary.csv")

    existing_metrics = read_optional_csv(output_dir / "arimax_metrics.csv")
    existing_forecasts = read_optional_csv(output_dir / "arimax_forecasts.csv")
    metric_rows = existing_metrics.to_dict("records") if not existing_metrics.empty else []
    forecast_frames = [existing_forecasts] if not existing_forecasts.empty else []
    completed_keys = arimax_completed_keys(existing_metrics)

    fit_plan = build_arimax_candidate_fit_plan(candidates, arimax_config)
    total_models = len(fit_plan)
    run_started = perf_counter()
    print(f"[ARIMAX] Starting Stage 4 grid: {total_models} model fits.", flush=True)

    if bool(analysis_policy.get("include_persistence_baseline", False)):
        for candidate in candidates:
            key = arimax_fit_key(candidate, "Persistence_rolling_horizon", None)
            if key in completed_keys:
                continue
            persistence_frame = build_arimax_persistence_baseline(candidate, analysis_policy, output_scale)
            if persistence_frame.empty:
                continue
            forecast_frames.append(persistence_frame)
            metric_rows.append(build_arimax_metric_row(persistence_frame, candidate, "Persistence_rolling_horizon", {}))
            completed_keys.add(key)
            write_arimax_partial_outputs(output_dir, metric_rows, forecast_frames, bool(forecasting_policy.get("write_full_forecasts", False)))

    completed_models = 0
    for candidate, order in fit_plan:
        p_value, d_value, q_value = order
        model_alias = f"ARIMAX_p{p_value}_d{d_value}_q{q_value}"
        key = arimax_fit_key(candidate, model_alias, order)
        if key in completed_keys:
            completed_models += 1
            continue
        model_started = perf_counter()
        print(
            f"[ARIMAX] Fitting {completed_models + 1}/{total_models}: "
            f"feature_set={candidate['feature_set']} order=({p_value},{d_value},{q_value}) "
            f"rolling_windows={rolling_max_windows_for_arimax(analysis_policy)}",
            flush=True,
        )
        try:
            forecast_frame = forecast_arimax_rolling_candidate(
                candidate=candidate,
                order=order,
                model_alias=model_alias,
                arimax_config=arimax_config,
                analysis_policy=analysis_policy,
                output_scale=output_scale,
            )
            metric_row = build_arimax_metric_row(
                forecast_frame,
                candidate,
                model_alias,
                {
                    "p": p_value,
                    "d": d_value,
                    "q": q_value,
                    "fit_seconds": perf_counter() - model_started,
                    "fit_status": "scored",
                },
            )
            forecast_frames.append(forecast_frame)
            metric_rows.append(metric_row)
        except Exception as exc:  # pragma: no cover - defensive for long optional run
            metric_rows.append(
                build_arimax_failed_metric_row(
                    candidate,
                    model_alias,
                    order,
                    perf_counter() - model_started,
                    exc,
                    output_scale,
                )
            )
        completed_keys.add(key)
        completed_models += 1
        elapsed_seconds = perf_counter() - run_started
        average_seconds = elapsed_seconds / max(completed_models, 1)
        remaining_seconds = max(total_models - completed_models, 0) * average_seconds
        print(
            f"[ARIMAX] Finished {completed_models}/{total_models} | "
            f"elapsed={format_duration(elapsed_seconds)} avg/model={format_duration(average_seconds)} "
            f"ETA={format_duration(remaining_seconds)}",
            flush=True,
        )
        write_arimax_partial_outputs(output_dir, metric_rows, forecast_frames, bool(forecasting_policy.get("write_full_forecasts", False)))

    metrics = pd.DataFrame(metric_rows)
    forecasts = pd.concat(forecast_frames, ignore_index=True) if forecast_frames else pd.DataFrame()
    top_models = build_arimax_top_models(metrics)
    if not top_models.empty:
        write_csv_output(top_models, output_dir / "arimax_top_models.csv")
    write_stage4_arimax_plots(
        metrics=metrics,
        forecasts=forecasts,
        top_models=top_models,
        baseline=analysis_policy.get("baseline", {}),
        output_dir=plots_dir,
    )
    return {
        "arimax_forecasts": forecasts,
        "arimax_metrics": metrics,
        "arimax_planning_summary": planning_summary,
        "arimax_feature_sets": feature_sets,
        "arimax_top_models": top_models,
    }

def run_legacy_arimax_forecasts(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    target_granularities: list[str],
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    forecasting_policy: dict[str, Any],
    analysis_policy: dict[str, Any],
    output_dir: Path,
    timestamp_column: str,
) -> dict[str, pd.DataFrame]:
    """Evaluate the legacy fixed-order ARIMAX path when explicitly enabled."""
    forecast_frames = []
    metric_rows = []
    skipped_rows = []
    arima_config = forecasting_policy.get("univariate", {}).get("arima", forecasting_policy.get("arima", {}))
    p_value, d_value, q_value = parse_arima_order(arima_config)
    train_fraction = protocol_train_test_boundary(forecasting_policy)
    max_train_rows = int(analysis_policy.get("max_train_rows", 12_000))
    write_full_forecasts = bool(forecasting_policy.get("write_full_forecasts", False))
    for granularity in target_granularities:
        id_key = f"subset_B_{granularity}"
        if id_key not in datasets:
            continue

        exogenous_columns = infer_exogenous_columns(datasets[id_key], target_column, timestamp_column)
        series_frame = build_forecasting_frame(
            datasets[id_key],
            id_key,
            target_column,
            timestamp_column,
            exogenous_columns=exogenous_columns,
        )
        train_frame, test_frame = split_train_test(series_frame, train_fraction)
        if len(train_frame) > max_train_rows:
            skipped_rows.append(
                {
                    "id_key": id_key,
                    "granularity": granularity,
                    "train_rows": len(train_frame),
                    "max_train_rows": max_train_rows,
                    "reason": "Skipped because statsforecast ARIMA with exogenous regressors performs a dense SVD that is not memory-safe at this row count.",
                }
            )
            continue

        if bool(analysis_policy.get("standardize_exogenous", True)):
            train_frame, test_frame = standardize_columns(train_frame, test_frame, exogenous_columns)
        frequency = statsforecast_frequency(granularity, granularity_options, resampling_policy)
        model_alias = f"ARIMAX_p{p_value}_d{d_value}_q{q_value}"
        forecast_frame = forecast_arimax(
            train_frame=train_frame,
            test_frame=test_frame,
            frequency=frequency,
            p_value=p_value,
            d_value=d_value,
            q_value=q_value,
            model_alias=model_alias,
            arima_config=arima_config,
            exogenous_columns=exogenous_columns,
        )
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
        )
        forecast_frame["exogenous_count"] = len(exogenous_columns)
        forecast_frames.append(forecast_frame)
        metric_rows.append(build_forecast_metric_row(forecast_frame, exogenous_columns=exogenous_columns))

    forecasts = (
        pd.concat(forecast_frames, ignore_index=True)
        if forecast_frames
        else pd.DataFrame(columns=["ds", "y", "forecast"])
    )
    metrics = (
        pd.DataFrame(metric_rows).sort_values(["granularity", "d"])
        if metric_rows
        else pd.DataFrame(columns=["granularity", "model", "mae", "rmse"])
    )
    if write_full_forecasts:
        write_csv_output(forecasts, output_dir / "arimax_forecasts.csv")
    return {"forecasts": forecasts, "metrics": metrics, "skipped": pd.DataFrame(skipped_rows)}

def forecast_arimax(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    frequency: str,
    p_value: int,
    d_value: int,
    q_value: int,
    model_alias: str,
    arima_config: dict[str, Any],
    exogenous_columns: list[str],
) -> pd.DataFrame:
    """Fit one fixed-order ARIMAX using known test-period exogenous values."""
    seasonal_order = tuple(
        int(value) for value in cast(list[int] | tuple[int, int, int], arima_config.get("seasonal_order", [0, 0, 0]))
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
    future_exogenous = test_frame[["unique_id", "ds"] + exogenous_columns]
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        forecast = forecast_engine.forecast(df=train_frame, h=len(test_frame), X_df=future_exogenous)

    forecast = forecast[["ds", model_alias]].rename(columns={model_alias: "forecast"})
    evaluated = test_frame[["ds", "y"]].merge(forecast, on="ds", how="inner")
    if len(evaluated) != len(test_frame):
        raise ValueError(
            f"Forecast/test timestamp alignment failed for {model_alias}: "
            f"{len(evaluated)} aligned rows out of {len(test_frame)} test rows."
        )
    evaluated.attrs["warning_count"] = len(caught_warnings)
    evaluated.attrs["warnings"] = sorted({str(item.message) for item in caught_warnings})
    return evaluated
