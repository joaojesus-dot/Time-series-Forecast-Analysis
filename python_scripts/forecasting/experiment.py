"""Resolve one experiment against the same candidate and model grids as the pipeline."""

from argparse import Namespace
from itertools import product
from pathlib import Path
from typing import Any

from .settings import load_forecasting_config
from ..config import read_json_config

FAMILY_STAGES = {
    "stage_3_univariate_mlp_3min": "mlp",
    "stage_3_univariate_arima_3min": "arima",
    "stage_3_univariate_exponential_smoothing_3min": "exponential_smoothing",
    "stage_3_univariate_lstm_3min": "lstm",
    "stage_4_multivariate_lstm_3min": "multivariate_lstm",
    "stage_4_arimax_3min": "arimax",
}
NEURAL = {"mlp", "lstm", "multivariate_lstm"}
MULTIVARIATE = {"multivariate_lstm", "arimax"}


def stage_policy(stage: str, device: str = "cpu") -> dict[str, Any]:
    return load_forecasting_config(Namespace(
        forecasting_stage=stage, plots_only=False, forecasting_smoke_test=False,
        max_candidates=None, max_learning_rates=None, forecasting_models=None, forecasting_device=device,
    ))


def model_policy(policy: dict, family: str) -> tuple[dict, dict]:
    if family in MULTIVARIATE:
        analysis = policy["multivariate"]
        return analysis, analysis["lstm" if family == "multivariate_lstm" else family]
    analysis = policy["univariate"]
    return analysis, analysis[family]


def configured_candidates(analysis: dict, model: dict, family: str) -> list[dict]:
    from ..models.helpers import build_candidate_label

    source = analysis if family in MULTIVARIATE else model
    return [
        {**row, "candidate_label": build_candidate_label(
            row["granularity"], row["difference_order"], row["training_smoothing_window"],
        )}
        for row in source["selected_candidate_combinations"]
    ]


def narrow_protocol(protocol: dict, candidates: list[dict]) -> None:
    protocol["target_granularities"] = list(dict.fromkeys(row["granularity"] for row in candidates))
    protocol["differentiation_orders"] = sorted({row["difference_order"] for row in candidates})
    protocol["train_only_smoothing_windows_by_granularity"] = {
        frequency: list(dict.fromkeys(
            row["training_smoothing_window"] for row in candidates if row["granularity"] == frequency
        ))
        for frequency in protocol["target_granularities"]
    }


def prepared_arima_candidates(policy: dict, candidates: list[dict], derived: Path) -> list[dict]:
    from ..models.helpers import build_univariate_preparation_candidates, select_configured_candidate_specs
    from ..preprocessing import build_feature_selection
    from ..preprocessing.boiler import load_derived_forecasting_datasets

    preprocessing = read_json_config("boiler_preprocessing.json", dict)
    target = build_feature_selection(read_json_config("boiler_family_reduction.json", list))["target_column"]
    protocol = dict(policy["experimental_protocol"])
    narrow_protocol(protocol, candidates)
    granularities = protocol["target_granularities"]
    resampling = preprocessing["resampling_policy"]
    datasets = load_derived_forecasting_datasets(
        derived, protocol["dataset_prefix"], list(dict.fromkeys(["raw", *granularities])),
        resampling["timestamp_column"],
    )
    prepared, _, _ = build_univariate_preparation_candidates(
        datasets, target, granularities, preprocessing["granularity_options"], resampling,
        protocol, resampling["timestamp_column"],
    )
    return select_configured_candidate_specs(prepared, {
        "use_selected_candidate_combinations": True, "selected_candidate_combinations": candidates,
    })


def neural_options(model: dict, family: str, candidate: dict) -> list[dict]:
    from ..models.helpers import learning_rates_for_candidate
    from ..models.lstm import configured_lstm_model_variants
    from ..models.mlp import configured_mlp_model_variants

    variants = configured_mlp_model_variants if family == "mlp" else configured_lstm_model_variants
    rates = model.get("learning_rate_grid", model.get("initial_learning_rate_grid", [0.001]))
    if "learning_rate_init" in candidate:
        candidate = {**candidate, "selected_learning_rate_init": candidate["learning_rate_init"]}
    return [
        {"variant": variant["name"], "learning_rate": rate}
        for variant in variants(model)
        for rate in learning_rates_for_candidate(candidate, rates, model)
    ]


def order_options(orders) -> list[dict]:
    return [{"p": p, "d": d, "q": q} for p, d, q, *_ in orders]


def experiment_options(stage: str, derived: Path, candidate_label: str | None = None) -> list[dict]:
    from ..models.arimax.arima import arima_orders_for_candidate
    from ..models.arimax.arimax import arimax_orders_for_feature_set
    from ..models.ets import exponential_smoothing_fit_variants

    family = FAMILY_STAGES[stage]
    policy = stage_policy(stage)
    analysis, model = model_policy(policy, family)
    candidates = configured_candidates(analysis, model, family)
    if candidate_label is not None:
        candidates = [row for row in candidates if row["candidate_label"] == candidate_label]
    if family == "arima" and candidates:
        # The approved ARIMA orders depend on the training series' local minima.
        candidates = prepared_arima_candidates(policy, candidates, derived)
    options = []
    for candidate in candidates:
        base = {"candidate": candidate["candidate_label"]}
        if family in MULTIVARIATE:
            for feature_set in analysis["feature_sets"]:
                choices = (
                    order_options(arimax_orders_for_feature_set(model, feature_set))
                    if family == "arimax" else neural_options(model, family, candidate)
                )
                options.extend({**base, "feature_set": feature_set, **choice} for choice in choices)
        elif family in NEURAL:
            options.extend({**base, **choice} for choice in neural_options(model, family, candidate))
        elif family == "arima":
            options.extend({**base, **choice} for choice in order_options(arima_orders_for_candidate(model, candidate)))
        else:
            for variant in exponential_smoothing_fit_variants(model):
                parameters = {key: variant[key] for key in ("alpha", "beta") if key in variant}
                options.append({**base, "variant": variant["kind"], **parameters})
    return options


def fixed_experiment_inputs(stage: str) -> dict:
    # Keep the study's selected one-minute input fixed while model settings change.
    inputs = {"candidate": "1min_d1_smooth_none"}
    if FAMILY_STAGES[stage] in MULTIVARIATE:
        inputs["feature_set"] = "subset_C"
    return inputs


def parameter_options(stage: str, derived: Path) -> list[dict]:
    """Describe the historically tried values without exposing the evaluation protocol."""
    fixed = fixed_experiment_inputs(stage)
    family = FAMILY_STAGES[stage]
    if family not in NEURAL:
        return [
            {key: value for key, value in option.items() if key not in fixed}
            for option in experiment_options(stage, derived, fixed["candidate"])
            if all(option[key] == value for key, value in fixed.items())
        ]

    _, model = model_policy(stage_policy(stage), family)
    candidate_settings = model.get("candidate_settings", {})
    current = candidate_settings.get(fixed["candidate"], {})
    rates = [
        *current.get("learning_rate_grid", []),
        *([current["learning_rate_init"]] if "learning_rate_init" in current else []),
        *model["learning_rate_grid"],
    ]
    for settings in candidate_settings.values():
        rates.extend(settings.get("learning_rate_grid", []))
        if "learning_rate_init" in settings:
            rates.append(settings["learning_rate_init"])
    steps = [settings["max_steps"] for settings in candidate_settings.values() if "max_steps" in settings]
    variants = model["model_variants"]

    if family == "mlp":
        # The one-layer MLP and the wider learning-rate grid were used in screening.
        screening = read_json_config("boiler_forecasting.json", dict)["univariate"]["mlp"]
        rates.extend(screening["learning_rate_grid"])
        steps.append(screening["max_steps"])
        architecture = {
            "num_layers": [*(row["num_layers"] for row in variants), screening["num_layers"]],
            "hidden_units": [row.get("hidden_units", "match_lookback") for row in variants],
        }
    else:
        architecture = {
            "num_layers": [row["encoder_n_layers"] for row in variants],
            "encoder_dropout": [row.get("encoder_dropout", model["encoder_dropout"]) for row in variants],
        }

    parameters = {"learning_rate": rates, **architecture, "max_steps": steps or [model["max_steps"]]}
    return [
        dict(zip(parameters, values, strict=True))
        for values in product(*(dict.fromkeys(values) for values in parameters.values()))
    ]


def matches_selection(selection: dict, options: list[dict]) -> bool:
    return any(
        entry.keys() == selection.keys() and all(
            type(value) is not bool and value == entry[key] for key, value in selection.items()
        )
        for entry in options
    )

def experiment_policy(
    stage: str, selection: dict, derived: Path, device: str = "cpu", *, model_parameters: bool = False,
) -> dict:
    from ..models.arimax.arima import arima_evaluation_modes
    from ..models.ets import exponential_smoothing_fit_variants
    from ..models.lstm import configured_lstm_model_variants
    from ..models.mlp import configured_mlp_model_variants

    family = FAMILY_STAGES[stage]
    if model_parameters:
        if not matches_selection(selection, parameter_options(stage, derived)):
            raise ValueError("Choose model settings from the historical experiment values.")
        selection = {**fixed_experiment_inputs(stage), **selection}
        if family in NEURAL:
            # JSON numbers like 2.0 compare equal to 2. The model requires integer layer and step counts.
            selection.update(num_layers=int(selection["num_layers"]), max_steps=int(selection["max_steps"]))
    elif not isinstance(selection.get("candidate"), str) or not matches_selection(
        selection, experiment_options(stage, derived, selection["candidate"]),
    ):
        raise ValueError("Choose a configuration from the current stage's experiment options.")
    if model_parameters and family in {"arima", "arimax"}:
        selection.update({key: int(selection[key]) for key in ("p", "d", "q")})

    candidate_label = selection["candidate"]
    policy = stage_policy(stage, device)
    analysis, model = model_policy(policy, family)
    policy["univariate"]["enabled"] = family not in MULTIVARIATE
    policy["multivariate"]["enabled"] = family in MULTIVARIATE
    for name in ("mlp", "lstm", "arima", "exponential_smoothing"):
        policy["univariate"].setdefault(name, {})["enabled"] = name == family
    model["enabled"] = True
    if family in MULTIVARIATE:
        analysis["model_family"] = "lstm" if family == "multivariate_lstm" else family
    candidate = next(row for row in configured_candidates(analysis, model, family) if row["candidate_label"] == candidate_label)
    narrow_protocol(policy["experimental_protocol"], [candidate])
    policy.update(write_full_forecasts=True, write_forecast_plots=True)
    if family in MULTIVARIATE:
        analysis.update(
            feature_sets=[selection["feature_set"]],
            target_granularities=[candidate["granularity"]],
            selected_candidate_combinations=[candidate],
        )
    else:
        model.update(use_selected_candidate_combinations=True, selected_candidate_combinations=[candidate])

    if family in NEURAL:
        variants = configured_mlp_model_variants if family == "mlp" else configured_lstm_model_variants
        if model_parameters:
            variant = {**variants(model)[0], "name": f"desktop_{family}"}
            if family == "mlp":
                hidden_units = selection["hidden_units"]
                variant.update(
                    num_layers=selection["num_layers"],
                    hidden_units_strategy="match_lookback" if hidden_units == "match_lookback" else "fixed",
                )
                if hidden_units != "match_lookback":
                    variant["hidden_units"] = int(hidden_units)
            else:
                variant.update(
                    encoder_n_layers=selection["num_layers"], decoder_layers=selection["num_layers"],
                    encoder_dropout=selection["encoder_dropout"],
                )
            model["model_variants"] = [variant]
        else:
            model["model_variants"] = [next(row for row in variants(model) if row["name"] == selection["variant"])]
        model["learning_rate_grid"] = [selection["learning_rate"]]
        model["use_selected_learning_rates"] = False
        # The candidate can override the family grid. Keep its other settings, including the training budget.
        for settings in model.get("candidate_settings", {}).values():
            settings["learning_rate_grid"] = [selection["learning_rate"]]
        if model_parameters:
            settings = model.setdefault("candidate_settings", {}).setdefault(candidate_label, {})
            max_steps = selection["max_steps"]
            settings.update(
                max_steps=max_steps,
                min_steps=min(settings.get("min_steps", model.get("min_steps", max_steps)), max_steps),
            )
    elif family in {"arima", "arimax"}:
        model["experiment_order"] = [selection[key] for key in ("p", "d", "q")]
        if family == "arima":
            modes = arima_evaluation_modes(model)
            model["evaluation_modes"] = ["rolling_horizon" if "rolling_horizon" in modes else modes[0]]
    else:
        model["experiment_variant"] = next(
            variant["name"] for variant in exponential_smoothing_fit_variants(model)
            if variant["kind"] == selection["variant"]
            and all(variant.get(key) == selection.get(key) for key in ("alpha", "beta"))
        )
    return policy
