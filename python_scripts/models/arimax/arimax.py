from __future__ import annotations

import json
import warnings
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np
import pandas as pd
from statsforecast import StatsForecast, __version__ as statsforecast_version
from statsforecast.models import ARIMA

from ..helpers import (
    contiguous_history_at,
    index_forecast_observations,
    reconstruct_neuralforecast_path,
    build_rolling_persistence_baseline,
    build_univariate_preparation_candidates,
    configured_multivariate_feature_sets,
    forecast_metrics,
    format_duration,
    select_configured_candidate_specs,
    write_csv_output,
)

from ...forecasting.artifacts import write_arimax_baseline
from ...preprocessing import apply_standard_scaler, fit_standard_scaler, infer_exogenous_columns
from ...preprocessing.boiler import ensure_feature_set_granularity_dataset

"""Stage 4 ARIMAX fitting and artifact writing."""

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

    horizon_steps = int(candidate["horizon_steps"])
    horizon = horizon_steps * pd.to_timedelta(str(candidate["frequency"]))
    target_history = cast(pd.DataFrame, candidate["prepared_frame"])
    if exog["ds"].duplicated().any():
        raise ValueError("ARIMAX sensor timestamps must be unique.")
    if standardize_exogenous:
        train_dates = target_history.loc[target_history["split"] == "train", "ds"]
        train_mask = exog["ds"].isin(train_dates)
        for column in exogenous_columns:
            scaler = fit_standard_scaler(exog.loc[train_mask, column])
            exog[column] = apply_standard_scaler(exog[column], scaler)

    # Fit scaling on observed training sensors, then align t to the target t + horizon.
    exog["ds"] += horizon
    prepared = target_history.merge(exog, on="ds", how="inner", validate="one_to_one")
    enriched = dict(candidate)
    enriched["prepared_frame"] = prepared
    enriched["target_history"] = target_history
    enriched["future_exogenous"] = exog.set_index("ds")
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
    selected_order = arimax_config.get("experiment_order")
    plan = [
        (candidate, order)
        for candidate in candidates
        for order in arimax_orders_for_feature_set(arimax_config, str(candidate["feature_set"]))
        if selected_order is None or list(order) == selected_order
    ]
    if selected_order is not None and len(plan) != 1:
        raise ValueError("An ARIMAX experiment requires exactly one available fit.")
    return plan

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
    step = pd.to_timedelta(str(candidate["frequency"]))
    horizon_steps = int(candidate["horizon_steps"])
    exog = candidate["future_exogenous"]
    target_history = candidate["target_history"]
    observed_targets = target_history.set_index("ds")["y"]
    reconstruction = {**candidate, "prepared_frame": target_history}
    indexed_observations = index_forecast_observations(reconstruction)
    p_value, d_value, q_value = order
    seasonal_order = tuple(int(value) for value in arimax_config.get("seasonal_order", [0, 0, 0]))
    for target_row in target_rows.itertuples(index=False):
        target_date = pd.Timestamp(getattr(target_row, "ds"))
        cutoff_date = target_date - step * horizon_steps
        history = contiguous_history_at(model_frame, cutoff_date, step)
        if len(history) <= max(p_value, q_value, d_value, 1):
            continue
        if int(candidate["difference_order"]) == 2 and cutoff_date - step not in observed_targets.index:
            continue
        future_dates = pd.date_range(cutoff_date + step, periods=horizon_steps, freq=step, name="ds")
        # This path depends on sensor values available by the issue time, even if future y is missing.
        future_x = exog.reindex(future_dates)
        if future_x.isna().any().any():
            continue
        future_x = future_x.reset_index().assign(unique_id=str(candidate["candidate_label"]))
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
                df=history[["unique_id", "ds", "y", *exogenous_columns]],
                h=horizon_steps,
                X_df=future_x[["unique_id", "ds", *exogenous_columns]],
            )
        warnings_seen.extend(str(item.message) for item in caught_warnings)
        if not pd.DatetimeIndex(forecast["ds"]).equals(future_dates):
            continue
        predicted, actual = reconstruct_neuralforecast_path(
            forecast[model_alias], cutoff_date, target_date, reconstruction, output_scale,
            indexed_observations=indexed_observations,
        )
        records.append({"issued_at": cutoff_date, "ds": target_date, "y": actual, "forecast": predicted})

    reconstructed = pd.DataFrame(records, columns=["issued_at", "ds", "y", "forecast"])
    if reconstructed.empty:
        return reconstructed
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

def build_arimax_persistence_baseline(
    candidate: dict[str, Any],
    analysis_policy: dict[str, Any],
    output_scale: str,
) -> pd.DataFrame:
    model_frame = build_arimax_model_frame(candidate)
    target_dates = model_frame[model_frame["split"] == "test"]["ds"].tail(rolling_max_windows_for_arimax(analysis_policy))
    frame = build_rolling_persistence_baseline(
        prepared_frame=cast(pd.DataFrame, candidate["target_history"]),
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

def load_arimax_checkpoint(
    output_dir: Path,
    candidates: list[dict[str, Any]],
    arimax_config: dict[str, Any],
    analysis_policy: dict[str, Any],
    output_scale: str,
    write_full_forecasts: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    resume_config = {key: value for key, value in arimax_config.items() if key != "resume_existing_outputs"}
    identity = sha256(json.dumps(
        [2, statsforecast_version, resume_config, analysis_policy, output_scale, write_full_forecasts],
        sort_keys=True,
    ).encode())
    for candidate in candidates:
        frame = candidate["prepared_frame"]
        candidate_settings = [
            candidate[key]
            for key in ("candidate_label", "frequency", "horizon_steps", "exogenous_columns", "scaler_row")
        ]
        identity.update(json.dumps(
            [candidate_settings, len(frame), list(frame.columns), frame.dtypes.astype(str).tolist()],
            sort_keys=True,
            default=str,
        ).encode())
        # These tables include the exact readings used for causal inversion and future exogenous rows.
        for source_frame in (frame, candidate.get("target_history"), candidate.get("future_exogenous")):
            if source_frame is not None:
                identity.update(pd.util.hash_pandas_object(source_frame, index=True).to_numpy().tobytes())

    checkpoint = output_dir / "arimax_resume.sha256"
    metrics_path = output_dir / "arimax_metrics.csv"
    forecasts_path = output_dir / "arimax_forecasts.csv"
    signature = identity.hexdigest().encode("ascii")
    if (
        arimax_config.get("resume_existing_outputs", False)
        and checkpoint.is_file()
        and checkpoint.read_bytes() == signature
    ):
        metrics = read_optional_csv(metrics_path)
        forecasts = read_optional_csv(forecasts_path) if write_full_forecasts else pd.DataFrame()
        if not metrics.empty:
            metrics = metrics.loc[metrics["fit_status"].eq("scored")]
        if not metrics.empty and (not write_full_forecasts or not forecasts.empty):
            if write_full_forecasts:
                # Forecasts written before an interrupted metrics update are not completed fits.
                keys = ["feature_set", "candidate_label", "model"]
                forecasts = forecasts.merge(metrics[keys].drop_duplicates(), on=keys)
            return metrics, forecasts

    # Clear files only for this ARIMAX grid. Older unsigned outputs cannot be resumed safely.
    for path in (checkpoint, metrics_path, forecasts_path, output_dir / "arimax_top_models.csv"):
        path.unlink(missing_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(signature)
    return pd.DataFrame(), pd.DataFrame()


def write_arimax_partial_outputs(
    output_dir: Path,
    metric_rows: list[dict[str, Any]],
    forecast_frames: list[pd.DataFrame],
    write_full_forecasts: bool,
) -> None:
    if write_full_forecasts and forecast_frames:
        forecasts = pd.concat(forecast_frames, ignore_index=True)
        forecasts = forecasts.drop_duplicates(subset=["feature_set", "candidate_label", "model", "ds"], keep="last")
        write_csv_output(forecasts, output_dir / "arimax_forecasts.csv")
    # Write metrics last so a completed fit always has its requested forecasts on disk.
    metrics = pd.DataFrame(metric_rows)
    if not metrics.empty:
        metrics = metrics.drop_duplicates(subset=["feature_set", "candidate_label", "model", "p", "d", "q"], keep="last")
        write_csv_output(metrics, output_dir / "arimax_metrics.csv")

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
    del reports_dir, target_granularities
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

    raise ValueError("Enable the Stage 4 ARIMAX policy with historical regressors for boiler forecasting.")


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

    write_full_forecasts = bool(forecasting_policy.get("write_full_forecasts", False))
    existing_metrics, existing_forecasts = load_arimax_checkpoint(
        output_dir, candidates, arimax_config, analysis_policy, output_scale, write_full_forecasts,
    )
    baseline = write_arimax_baseline(
        output_dir, analysis_policy.get("baseline", {}), str(forecasting_policy.get("active_stage") or "Stage 4 ARIMAX"),
    )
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
            write_arimax_partial_outputs(output_dir, metric_rows, forecast_frames, write_full_forecasts)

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
        write_arimax_partial_outputs(output_dir, metric_rows, forecast_frames, write_full_forecasts)

    metrics = pd.DataFrame(metric_rows)
    forecasts = pd.concat(forecast_frames, ignore_index=True) if forecast_frames else pd.DataFrame()
    top_models = build_arimax_top_models(metrics)
    if not top_models.empty:
        write_csv_output(top_models, output_dir / "arimax_top_models.csv")
    write_stage4_arimax_plots(
        metrics=metrics,
        forecasts=forecasts,
        top_models=top_models,
        baseline=baseline,
        output_dir=plots_dir,
    )
    return {
        "arimax_forecasts": forecasts,
        "arimax_metrics": metrics,
        "arimax_planning_summary": planning_summary,
        "arimax_feature_sets": feature_sets,
        "arimax_top_models": top_models,
    }
