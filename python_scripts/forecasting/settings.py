"""Resolve the selected forecasting policy and CLI overrides."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


from ..config import CONFIG_DIR, read_json_config


def load_forecasting_config(args: argparse.Namespace) -> dict[str, Any]:
    filename = "boiler_forecasting.json"
    config = read_json_config(filename, dict)
    for section in ("experimental_protocol", "stages"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"{CONFIG_DIR / filename}: expected a {section!r} object.")
    # The CLI stage overrides the default from the configuration file.
    stage_name = args.forecasting_stage if args.forecasting_stage is not None else config.get("active_stage")
    if isinstance(stage_name, str):
        stage_name = stage_name.strip()
        config["active_stage"] = stage_name

    # The offline comparison has no runnable forecasting configuration.
    if stage_name in ("stage_3_univariate_model_comparison", "stage_4_multivariate_model_comparison"):
        if not args.plots_only:
            raise ValueError(f"Forecasting stage '{stage_name}' requires --plots-only.")
    else:
        apply_forecasting_stage_config(config)
    # The stage sets the experiment defaults. Runtime overrides apply the smoke profile and then explicit flags.
    apply_forecasting_runtime_overrides(config, args)
    return config


def apply_forecasting_runtime_overrides(forecasting_config: dict[str, Any], args: argparse.Namespace) -> None:
    univariate_config = forecasting_config.setdefault("univariate", {})
    mlp_config = univariate_config.setdefault("mlp", {})
    if args.forecasting_smoke_test:
        profile = read_json_config("boiler_smoke_test.json", dict)
        mlp_config.update(profile["mlp_settings"])
        forecasting_config.setdefault("run_tracking", {}).update(profile["run_tracking"])
    # Explicit CLI limits override the smoke profile when both are supplied.
    for setting, limit in (
        ("candidate_limit", args.max_candidates),
        ("learning_rate_limit", args.max_learning_rates),
    ):
        if limit is not None:
            mlp_config[setting] = limit
    if args.forecasting_models is not None:
        apply_forecasting_model_filter(univariate_config, args.forecasting_models)
    if args.forecasting_device is not None:
        apply_forecasting_device(forecasting_config, args.forecasting_device)


def apply_forecasting_device(forecasting_config: dict[str, Any], device: str) -> None:
    """Apply the same accelerator to the neural defaults and their configured variants."""
    for analysis, families in (("univariate", ("mlp", "lstm")), ("multivariate", ("lstm",))):
        for family in families:
            model = forecasting_config.get(analysis, {}).get(family)
            if not isinstance(model, dict):
                continue
            variants = model.get("model_variants", [])
            for settings in (model, *(variants if isinstance(variants, list) else [])):
                if isinstance(settings, dict):
                    settings["accelerator"] = device
                    if device == "cpu":
                        settings["dataloader_pin_memory"] = False


def apply_forecasting_model_filter(univariate_config: dict[str, Any], configured_models: str) -> None:
    aliases = {
        "mlp": "mlp",
        "arima": "arima",
        "ets": "exponential_smoothing",
        "exponential_smoothing": "exponential_smoothing",
        "exponential-smoothing": "exponential_smoothing",
    }
    requested = {
        aliases.get(item.strip().lower(), item.strip().lower())
        for item in configured_models.split(",")
        if item.strip()
    }
    if not requested:
        raise ValueError("--forecasting-models must include at least one model family.")
    if "all" in requested:
        return
    valid = {"mlp", "arima", "exponential_smoothing"}
    unknown = requested - valid
    if unknown:
        valid_labels = "mlp, arima, ets"
        raise ValueError(f"Unknown --forecasting-models value(s): {', '.join(sorted(unknown))}. Use: {valid_labels}.")

    univariate_config.setdefault("mlp", {})["enabled"] = "mlp" in requested
    univariate_config.setdefault("arima", {})["enabled"] = "arima" in requested
    univariate_config.setdefault("exponential_smoothing", {})["enabled"] = "exponential_smoothing" in requested


def apply_forecasting_stage_config(forecasting_config: dict[str, Any]) -> None:
    stage_name = forecasting_config.get("active_stage")
    if not stage_name:
        return

    stages = forecasting_config.get("stages", {})
    if not isinstance(stages, dict):
        raise TypeError("forecasting stages must be configured as an object.")
    stage_config = stages.get(str(stage_name))
    if not isinstance(stage_config, dict):
        raise ValueError(f"Active forecasting stage '{stage_name}' is not defined in config.")
    if stage_config.get("runnable") is False:
        raise ValueError(
            f"Forecasting stage '{stage_name}' is a placeholder pending review and is not runnable yet."
        )

    protocol = forecasting_config.setdefault("experimental_protocol", {})
    univariate = forecasting_config.setdefault("univariate", {})
    multivariate = forecasting_config.setdefault("multivariate", {})
    mlp = univariate.setdefault("mlp", {})
    tracking = forecasting_config.setdefault("run_tracking", {})

    if "forecast_horizon" in stage_config:
        protocol["forecast_horizon"] = stage_config["forecast_horizon"]
    if "selection_mode" in stage_config:
        mlp["selection_mode"] = stage_config["selection_mode"]
        univariate.setdefault("lstm", {})["selection_mode"] = stage_config["selection_mode"]
    if "use_selected_candidate_combinations" in stage_config:
        mlp["use_selected_candidate_combinations"] = bool(stage_config["use_selected_candidate_combinations"])
    if "candidate_selection" in stage_config:
        apply_stage_candidate_selection(forecasting_config, stage_config)
    if "run_tracking_tag" in stage_config:
        tracking["tag"] = stage_config["run_tracking_tag"]
    if "preserve_existing_forecasting_outputs" in stage_config:
        forecasting_config["preserve_existing_forecasting_outputs"] = bool(
            stage_config["preserve_existing_forecasting_outputs"]
        )

    # Keep the stage override order, including the original MLP settings object.
    if isinstance(settings := stage_config.get("univariate_settings"), dict):
        univariate.update(settings)
    if isinstance(settings := stage_config.get("mlp_settings"), dict):
        mlp.update(settings)
    for family in ("arima", "exponential_smoothing", "lstm"):
        if isinstance(settings := stage_config.get(f"{family}_settings"), dict):
            univariate.setdefault(family, {}).update(settings)
    if isinstance(settings := stage_config.get("multivariate_settings"), dict):
        multivariate.update(settings)


def apply_stage_candidate_selection(forecasting_config: dict[str, Any], stage_config: dict[str, Any]) -> None:
    # Stages share named candidate sets so the horizon experiments can reuse the same preprocessing choices.
    selection_name = str(stage_config["candidate_selection"])
    selections = forecasting_config.get("candidate_selections", {})
    if not isinstance(selections, dict):
        raise TypeError("forecasting candidate_selections must be configured as an object.")
    candidates = selections.get(selection_name)
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"Forecasting candidate selection {selection_name!r} is not defined or is empty.")

    univariate = forecasting_config["univariate"]
    selection = {"candidate_selection": selection_name, "selected_candidate_combinations": candidates}
    univariate["mlp"].update(selection)
    selection["use_selected_candidate_combinations"] = bool(stage_config.get("use_selected_candidate_combinations", False))
    for family in ("arima", "exponential_smoothing", "lstm"):
        univariate.setdefault(family, {}).update(selection)
    forecasting_config["multivariate"].update(selection)
