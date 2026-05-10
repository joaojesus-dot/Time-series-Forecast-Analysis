from __future__ import annotations

"""MLP model implementation.

This module contains the Stage 1 screening MLP, Stage 2 baseline MLP, and Stage
3 advanced MLP variants. Shared candidate preparation remains in helpers so the
same selected preprocessing candidates can be reused by LSTM, ARIMA, and ETS.
"""

from ..helpers import *  # noqa: F403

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

def select_hidden_units(lookback_steps: int, mlp_config: dict[str, Any]) -> int:
    strategy = str(mlp_config.get("hidden_units_strategy", "match_lookback"))
    if strategy == "match_lookback":
        return int(lookback_steps)
    return int(mlp_config.get("hidden_units", lookback_steps))

def select_hidden_layer_sizes(lookback_steps: int, mlp_config: dict[str, Any]) -> tuple[int, ...]:
    first_hidden_units = select_hidden_units(lookback_steps, mlp_config)
    return tuple(first_hidden_units for _ in range(max(1, int(mlp_config.get("num_layers", 1)))))

