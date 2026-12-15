"""LSTM model implementations.

Both univariate Stage 3 LSTM and multivariate Stage 4 LSTM live here because
they use the same NeuralForecast LSTM settings and differ mainly by whether
historical exogenous regressors are attached.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, cast
import warnings

import pandas as pd

from ...forecasting.artifacts import write_csv_output
from ..helpers import (
    build_prepared_windows,
    build_training_history_frame,
    build_training_summary_frame,
    build_univariate_preparation_candidates,
    configured_multivariate_feature_sets,
    format_duration,
    format_learning_rate_alias,
    learning_rates_for_candidate,
    limit_sequence,
    rolling_max_windows_for_granularity,
    select_configured_candidate_specs,
)
from ..mlp import build_neural_mlp_test_forecast, mlp_candidate_settings  # noqa: F401
from ...plots.stage_4_lstm import write_multivariate_lstm_plots
from ...preprocessing import (
    apply_standard_scaler,
    fit_standard_scaler,
    infer_exogenous_columns,
)
from ...preprocessing.boiler import ensure_feature_set_granularity_dataset
from ...preprocessing.exploration import forecast_metrics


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
    from neuralforecast import NeuralForecast
    from neuralforecast.models import LSTM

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
    neural_model = LSTM(**model_kwargs)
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
def run_multivariate_lstm_forecasts(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    forecasting_policy: dict[str, Any],
    analysis_policy: dict[str, Any],
    output_dir: Path,
    plots_dir: Path,
    derived_data_dir: Path,
    timestamp_column: str,
) -> dict[str, pd.DataFrame]:
    """Compare historical-exogenous LSTM feature sets on the final Stage 4 candidate."""
    lstm_config = multivariate_lstm_config(analysis_policy)
    candidate_specs, feature_sets = build_multivariate_lstm_candidates(
        datasets=datasets,
        target_column=target_column,
        granularity_options=granularity_options,
        resampling_policy=resampling_policy,
        forecasting_policy=forecasting_policy,
        analysis_policy=analysis_policy,
        lstm_config=lstm_config,
        derived_data_dir=derived_data_dir,
        timestamp_column=timestamp_column,
    )
    if not feature_sets.empty:
        write_csv_output(feature_sets, output_dir / "multivariate_lstm_feature_sets.csv")

    results = run_multivariate_lstm_test_comparison(
        candidate_specs=candidate_specs,
        lstm_config=lstm_config,
        analysis_policy=analysis_policy,
        write_full_forecasts=bool(forecasting_policy.get("write_full_forecasts", False)),
        output_dir=output_dir,
    )
    write_multivariate_lstm_plots(
        forecasts=results["multivariate_lstm_forecasts"],
        metrics=results["multivariate_lstm_metrics"],
        training_history=results["multivariate_lstm_training_history"],
        baseline=analysis_policy.get("baseline", {}),
        output_dir=plots_dir,
    )
    return {
        **results,
        "multivariate_lstm_feature_sets": feature_sets,
    }

def multivariate_lstm_config(analysis_policy: dict[str, Any]) -> dict[str, Any]:
    """Merge Stage 4 candidate-selection switches into the nested LSTM config."""
    config = dict(analysis_policy.get("lstm", {}))
    for key in [
        "candidate_selection",
        "selected_candidate_combinations",
        "use_selected_candidate_combinations",
    ]:
        if key in analysis_policy:
            config[key] = analysis_policy[key]
    config.setdefault("selection_mode", "stage_4_multivariate_lstm_3min")
    config.setdefault("forecast_output_scale", "scaled")
    return config

def build_multivariate_lstm_candidates(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    forecasting_policy: dict[str, Any],
    analysis_policy: dict[str, Any],
    lstm_config: dict[str, Any],
    derived_data_dir: Path,
    timestamp_column: str,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Build one prepared target candidate per configured historical-exogenous feature set."""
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
    base_candidates = select_configured_candidate_specs(base_candidates, lstm_config)

    feature_set_rows = []
    multivariate_candidates: list[dict[str, Any]] = []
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
            candidate = attach_historical_exogenous_features(
                candidate=base_candidate,
                feature_frame=feature_frame,
                feature_set=feature_set,
                target_column=target_column,
                timestamp_column=timestamp_column,
                standardize_exogenous=bool(analysis_policy.get("standardize_exogenous", True)),
            )
            multivariate_candidates.append(candidate)
            feature_set_rows.append(
                {
                    "feature_set": feature_set,
                    "candidate_label": candidate["candidate_label"],
                    "granularity": granularity,
                    "target_candidate": base_candidate["candidate_label"],
                    "exogenous_timing": str(analysis_policy.get("exogenous_timing", "historical")),
                    "exogenous_count": len(candidate["exogenous_columns"]),
                    "exogenous_columns": ", ".join(candidate["exogenous_columns"]),
                    "train_windows": len(candidate["train_windows"]["x"]),
                    "test_windows": len(candidate["test_windows"]["x"]),
                }
            )
    return multivariate_candidates, pd.DataFrame(feature_set_rows)

def attach_historical_exogenous_features(
    candidate: dict[str, Any],
    feature_frame: pd.DataFrame,
    feature_set: str,
    target_column: str,
    timestamp_column: str,
    standardize_exogenous: bool,
) -> dict[str, Any]:
    """Join train-standardized level exogenous columns onto a prepared target candidate."""
    exogenous_columns = infer_exogenous_columns(feature_frame, target_column, timestamp_column)
    if not exogenous_columns:
        raise ValueError(f"Feature set '{feature_set}' has no numeric exogenous columns.")

    exog = feature_frame[[timestamp_column, *exogenous_columns]].copy()
    exog[timestamp_column] = pd.to_datetime(exog[timestamp_column], errors="coerce")
    for column in exogenous_columns:
        exog[column] = pd.to_numeric(exog[column], errors="coerce")
    exog = exog.dropna(subset=[timestamp_column, *exogenous_columns]).rename(columns={timestamp_column: "ds"})

    prepared = cast(pd.DataFrame, candidate["prepared_frame"]).merge(exog, on="ds", how="inner", validate="one_to_one")
    if standardize_exogenous:
        train_mask = prepared["split"] == "train"
        for column in exogenous_columns:
            scaler = fit_standard_scaler(prepared.loc[train_mask, column])
            prepared[column] = apply_standard_scaler(prepared[column], scaler)

    enriched = dict(candidate)
    enriched["prepared_frame"] = prepared
    enriched["feature_set"] = feature_set
    enriched["base_candidate_label"] = str(candidate["candidate_label"])
    enriched["candidate_label"] = f"{candidate['candidate_label']}_{feature_set}"
    enriched["exogenous_columns"] = exogenous_columns
    enriched["exogenous_timing"] = "historical"
    enriched["train_windows"] = build_prepared_windows(
        prepared,
        "train",
        int(candidate["lookback_steps"]),
        int(candidate["horizon_steps"]),
        str(candidate["frequency"]),
    )
    enriched["test_windows"] = build_prepared_windows(
        prepared,
        "test",
        int(candidate["lookback_steps"]),
        int(candidate["horizon_steps"]),
        str(candidate["frequency"]),
    )
    return enriched

def run_multivariate_lstm_test_comparison(
    candidate_specs: list[dict[str, Any]],
    lstm_config: dict[str, Any],
    analysis_policy: dict[str, Any],
    write_full_forecasts: bool,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Fit the Stage 4 LSTM once per historical-exogenous feature set."""
    if not candidate_specs:
        return empty_multivariate_lstm_results()

    metric_rows = []
    test_forecasts = []
    training_history_frames = []
    learning_rates = [float(value) for value in lstm_config.get("learning_rate_grid", [0.01])]
    model_variants = configured_lstm_model_variants(lstm_config)
    candidate_specs = limit_sequence(candidate_specs, lstm_config.get("candidate_limit"))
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
            "[Stage 4 LSTM] Starting multivariate candidate review: "
            f"{len(candidate_specs)} feature-set candidates, {total_models} model fits.",
            flush=True,
        )

    for candidate in candidate_specs:
        if candidate["train_windows"]["x"].empty or candidate["test_windows"]["x"].empty:
            continue
        settings_candidate = dict(candidate)
        settings_candidate["candidate_label"] = candidate.get("base_candidate_label", candidate["candidate_label"])
        candidate_settings = mlp_candidate_settings(settings_candidate, lstm_config)
        candidate_learning_rates = learning_rates_for_candidate(settings_candidate, learning_rates, lstm_config)
        for variant in model_variants:
            variant_config = lstm_config_for_candidate(
                lstm_config_for_variant(lstm_config, variant),
                candidate_settings,
            )
            encoder_hidden_size = select_lstm_hidden_size(candidate["lookback_steps"], variant_config)
            decoder_hidden_size = select_lstm_decoder_hidden_size(encoder_hidden_size, variant_config)
            model_name = lstm_model_name(variant_config)
            for learning_rate_init in candidate_learning_rates:
                model_started = perf_counter()
                print(
                    f"[Stage 4 LSTM] Training {completed_models + 1}/{total_models}: "
                    f"feature_set={candidate['feature_set']} candidate={candidate['base_candidate_label']} "
                    f"hist_exog={len(candidate['exogenous_columns'])} lr={learning_rate_init:g}",
                    flush=True,
                )
                test_forecast, warning_messages, training_history = forecast_multivariate_lstm_candidate(
                    candidate=candidate,
                    encoder_hidden_size=encoder_hidden_size,
                    decoder_hidden_size=decoder_hidden_size,
                    learning_rate_init=float(learning_rate_init),
                    lstm_config=variant_config,
                )
                if not training_history.empty:
                    training_history["model"] = model_name
                    training_history["model_variant"] = str(variant_config["name"])
                    training_history["feature_set"] = candidate["feature_set"]
                    training_history["granularity"] = candidate["granularity"]
                    training_history["candidate_label"] = candidate["candidate_label"]
                    training_history["base_candidate_label"] = candidate["base_candidate_label"]
                    training_history["learning_rate_init"] = float(learning_rate_init)
                    training_history["encoder_n_layers"] = int(variant_config.get("encoder_n_layers", 1))
                    training_history["decoder_layers"] = int(variant_config.get("decoder_layers", 1))
                    training_history["encoder_hidden_size"] = encoder_hidden_size
                    training_history["decoder_hidden_size"] = decoder_hidden_size
                    training_history["encoder_dropout"] = float(variant_config.get("encoder_dropout", 0.0))
                    training_history_frames.append(training_history)
                completed_models += 1
                if test_forecast.empty:
                    continue
                metrics = forecast_metrics(test_forecast["y"], test_forecast["forecast"])
                model_seconds = perf_counter() - model_started
                elapsed_seconds = perf_counter() - run_started
                average_seconds = elapsed_seconds / max(completed_models, 1)
                remaining_seconds = max(total_models - completed_models, 0) * average_seconds
                print(
                    f"[Stage 4 LSTM] Finished {completed_models}/{total_models} in "
                    f"{format_duration(model_seconds)} | R2={metrics['r2']:.4f} "
                    f"ETA={format_duration(remaining_seconds)}",
                    flush=True,
                )
                test_forecast["model"] = model_name
                test_forecast["model_variant"] = str(variant_config["name"])
                test_forecast["feature_set"] = candidate["feature_set"]
                test_forecast["granularity"] = candidate["granularity"]
                test_forecast["split"] = "test"
                test_forecast["candidate_label"] = candidate["candidate_label"]
                test_forecast["base_candidate_label"] = candidate["base_candidate_label"]
                test_forecast["learning_rate_init"] = float(learning_rate_init)
                test_forecast["encoder_dropout"] = float(variant_config.get("encoder_dropout", 0.0))
                test_forecast["exogenous_count"] = len(candidate["exogenous_columns"])
                test_forecast["forecast_output_scale"] = str(variant_config.get("forecast_output_scale", "scaled"))
                test_forecasts.append(test_forecast)
                metric_rows.append(
                    {
                        "model": model_name,
                        "model_variant": str(variant_config["name"]),
                        "split": "test",
                        "feature_set": candidate["feature_set"],
                        "candidate_label": candidate["candidate_label"],
                        "base_candidate_label": candidate["base_candidate_label"],
                        "granularity": candidate["granularity"],
                        "difference_order": candidate["difference_order"],
                        "transform_name": candidate["transform_name"],
                        "training_smoothing_window": candidate["training_smoothing_window"],
                        "lookback_steps": candidate["lookback_steps"],
                        "horizon_steps": candidate["horizon_steps"],
                        "forecast_output_scale": str(variant_config.get("forecast_output_scale", "scaled")),
                        "learning_rate_init": float(learning_rate_init),
                        "encoder_n_layers": int(variant_config.get("encoder_n_layers", 1)),
                        "encoder_hidden_size": encoder_hidden_size,
                        "encoder_dropout": float(variant_config.get("encoder_dropout", 0.0)),
                        "decoder_layers": int(variant_config.get("decoder_layers", 1)),
                        "decoder_hidden_size": decoder_hidden_size,
                        "recurrent": bool(variant_config.get("recurrent", False)),
                        "exogenous_timing": str(analysis_policy.get("exogenous_timing", "historical")),
                        "hist_exog_count": len(candidate["exogenous_columns"]),
                        "hist_exog_list": ", ".join(candidate["exogenous_columns"]),
                        "futr_exog_list": "",
                        "min_steps": int(variant_config.get("min_steps", 5000)),
                        "max_steps": int(variant_config.get("max_steps", 5000)),
                        "training_seconds": model_seconds,
                        "warning_count": len(warning_messages),
                        "warnings": "; ".join(warning_messages),
                        **metrics,
                    }
                )

    metrics_frame = pd.DataFrame(metric_rows)
    forecast_frame = pd.concat(test_forecasts, ignore_index=True) if test_forecasts else pd.DataFrame()
    training_history = (
        pd.concat(training_history_frames, ignore_index=True)
        if training_history_frames
        else pd.DataFrame()
    )
    training_summary = build_training_summary_frame(training_history, metrics_frame)
    if write_full_forecasts and not forecast_frame.empty:
        write_csv_output(forecast_frame, output_dir / "multivariate_lstm_forecasts.csv")
    if not metrics_frame.empty:
        write_csv_output(metrics_frame, output_dir / "multivariate_lstm_metrics.csv")
    if not training_history.empty:
        write_csv_output(training_history, output_dir / "training_results" / "multivariate_lstm_training_history.csv")
    return {
        "multivariate_lstm_forecasts": forecast_frame,
        "multivariate_lstm_metrics": metrics_frame,
        "multivariate_lstm_test_comparison": metrics_frame.copy(),
        "multivariate_lstm_training_history": training_history,
        "multivariate_lstm_training_summary": training_summary,
    }

def forecast_multivariate_lstm_candidate(
    candidate: dict[str, Any],
    encoder_hidden_size: int,
    decoder_hidden_size: int,
    learning_rate_init: float,
    lstm_config: dict[str, Any],
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Fit one NeuralForecast LSTM using target history plus historical exogenous values."""
    from neuralforecast import NeuralForecast
    from neuralforecast.models import LSTM

    exogenous_columns = list(candidate["exogenous_columns"])
    prepared = cast(pd.DataFrame, candidate["prepared_frame"]).dropna(subset=["model_series", *exogenous_columns])
    if prepared.empty:
        return pd.DataFrame(columns=["ds", "y", "forecast"]), [], pd.DataFrame()
    test_size = int((prepared["split"] == "test").sum())
    if test_size <= 0:
        return pd.DataFrame(columns=["ds", "y", "forecast"]), [], pd.DataFrame()

    model_alias = f"LSTM_{candidate['feature_set']}_lr_{format_learning_rate_alias(learning_rate_init)}"
    forecast_frame = prepared[["unique_id", "ds", "model_series", *exogenous_columns]].rename(
        columns={"model_series": "y"}
    )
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
        "encoder_dropout": float(lstm_config.get("encoder_dropout", 0.0)),
        "decoder_hidden_size": int(decoder_hidden_size),
        "decoder_layers": int(lstm_config.get("decoder_layers", 1)),
        "hist_exog_list": exogenous_columns,
        "futr_exog_list": None,
        "exclude_insample_y": bool(lstm_config.get("exclude_insample_y", False)),
        "recurrent": bool(lstm_config.get("recurrent", False)),
        "max_steps": int(lstm_config.get("max_steps", 5000)),
        "min_steps": int(lstm_config.get("min_steps", 5000)),
        "learning_rate": float(learning_rate_init),
        "batch_size": int(lstm_config.get("batch_size", 1)),
        "windows_batch_size": int(lstm_config.get("windows_batch_size", 4096)),
        "inference_windows_batch_size": int(lstm_config.get("inference_windows_batch_size", -1)),
        "scaler_type": str(lstm_config.get("scaler_type", "identity")),
        "random_seed": int(lstm_config.get("random_state", 42)),
        "alias": model_alias,
        "accelerator": str(lstm_config.get("accelerator", "auto")),
        "devices": int(lstm_config.get("devices", 1)),
        "dataloader_kwargs": dataloader_kwargs,
        "logger": False,
        "enable_checkpointing": False,
        "enable_model_summary": False,
        "enable_progress_bar": False,
    }
    neural_model = LSTM(**model_kwargs)
    engine = NeuralForecast(models=[neural_model], freq=str(candidate["frequency"]))
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        cross_validation = engine.cross_validation(
            df=forecast_frame,
            n_windows=None,
            val_size=0,
            test_size=test_size,
            step_size=1,
            refit=False,
            verbose=False,
        )
    fitted_model = engine.models[0] if getattr(engine, "models", None) else neural_model
    aligned = build_neural_mlp_test_forecast(
        cross_validation=cast(pd.DataFrame, cross_validation),
        model_alias=model_alias,
        candidate=candidate,
        output_scale=str(lstm_config.get("forecast_output_scale", "scaled")),
    )
    return aligned, sorted({str(item.message) for item in caught_warnings}), build_training_history_frame(fitted_model)

def empty_multivariate_lstm_results() -> dict[str, pd.DataFrame]:
    return {
        "multivariate_lstm_forecasts": pd.DataFrame(),
        "multivariate_lstm_metrics": pd.DataFrame(),
        "multivariate_lstm_test_comparison": pd.DataFrame(),
        "multivariate_lstm_training_history": pd.DataFrame(),
        "multivariate_lstm_training_summary": pd.DataFrame(),
    }
