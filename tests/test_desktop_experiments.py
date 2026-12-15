from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import unittest
from unittest.mock import patch

import pandas as pd

from python_scripts.desktop.__main__ import DATASET, manual_summary, stage_data
from python_scripts.desktop.data import workspace_data
from python_scripts.preprocessing.boiler import load_forecasting_inputs
from python_scripts.forecasting.experiment import (
    FAMILY_STAGES, MULTIVARIATE, NEURAL, configured_candidates, experiment_options, experiment_policy,
    model_policy, parameter_options, stage_policy,
)
from python_scripts.models.arimax.arima import build_arima_candidate_fit_plan
from python_scripts.models.arimax.arimax import build_arimax_candidate_fit_plan
from python_scripts.models.ets import build_exponential_smoothing_candidate_fit_plan
from python_scripts.models.helpers import learning_rates_for_candidate
from python_scripts.models.lstm import configured_lstm_model_variants, multivariate_lstm_config
from python_scripts.models.mlp import configured_mlp_model_variants


class DesktopExperimentTests(unittest.TestCase):
    def test_sparse_checkout_recovers_only_tracked_inputs_and_reuses_them(self):
        stage = "stage_3_univariate_exponential_smoothing_3min"
        files = ("derived/subset_B_1min.csv", "derived/subset_B_raw.csv")

        def git(*args):
            if args[0] == "rev-parse":
                return "recorded-tree"
            if args[0] == "ls-tree":
                self.assertNotIn("columns.csv", args)
                return "\n".join(files)
            self.assertEqual(args[-2:], files)
            archive = next(arg.removeprefix("--output=") for arg in args if arg.startswith("--output="))
            with ZipFile(archive, "w") as output:
                for file in files:
                    output.writestr(file, "date,sensor\n")
            return ""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            requested, cache = root / "data", root / "cache"
            with patch("python_scripts.desktop.data.git_output", side_effect=git) as calls:
                recovered = workspace_data(requested, stage, cache)
                self.assertEqual(recovered, workspace_data(requested, stage, cache))
                self.assertEqual(sum(call.args[0] == "archive" for call in calls.call_args_list), 1)
            self.assertTrue(all((recovered / DATASET / file).is_file() for file in files))
            self.assertFalse(requested.exists())
            with self.assertRaisesRegex(ValueError, "Boiler data are missing"):
                workspace_data(requested, stage, None)

    def test_one_configuration_for_every_family(self):
        def prepared(_policy, candidates, _derived):
            frame = pd.DataFrame({"split": ["train"] * 32, "y": [0.0, 3.0, 1.0, 5.0] * 8})
            return [{**candidate, "prepared_frame": frame} for candidate in candidates]

        with patch("python_scripts.forecasting.experiment.prepared_arima_candidates", side_effect=prepared):
            for stage, family in FAMILY_STAGES.items():
                with self.subTest(family=family):
                    data = Path("unused")
                    options = experiment_options(stage, data)
                    self.assertGreater(len(options), 1)
                    selected = options[-1]
                    policy = experiment_policy(stage, selected, data)
                    analysis, model = model_policy(policy, family)
                    self.assertTrue(model["enabled"])
                    self.assertEqual(policy["univariate"]["enabled"], family not in MULTIVARIATE)
                    self.assertEqual(policy["multivariate"]["enabled"], family in MULTIVARIATE)
                    self.assertEqual(
                        [name for name in ("mlp", "lstm", "arima", "exponential_smoothing")
                         if policy["univariate"][name]["enabled"]],
                        [] if family in MULTIVARIATE else [family],
                    )
                    candidates = configured_candidates(analysis, model, family)
                    self.assertEqual(len(candidates), 1)
                    self.assertEqual(policy["experimental_protocol"]["target_granularities"], [candidates[0]["granularity"]])
                    if family in MULTIVARIATE:
                        self.assertEqual(analysis["feature_sets"], [selected["feature_set"]])
                    if family in NEURAL:
                        if family == "multivariate_lstm":
                            model = multivariate_lstm_config(analysis)
                        variants = configured_mlp_model_variants if family == "mlp" else configured_lstm_model_variants
                        self.assertEqual([row["name"] for row in variants(model)], [selected["variant"]])
                        self.assertEqual(
                            list(learning_rates_for_candidate(candidates[0], model["learning_rate_grid"], model)),
                            [selected["learning_rate"]],
                        )
                    elif family == "arima":
                        fits = build_arima_candidate_fit_plan(prepared(policy, candidates, data), model)
                        self.assertEqual([row[1:4] for row in fits], [(selected["p"], selected["d"], selected["q"])])
                    elif family == "arimax":
                        fits = build_arimax_candidate_fit_plan(
                            [{**candidates[0], "feature_set": selected["feature_set"]}], model,
                        )
                        self.assertEqual([row[1] for row in fits], [(selected["p"], selected["d"], selected["q"])])
                    else:
                        fits = build_exponential_smoothing_candidate_fit_plan(candidates, model)
                        self.assertEqual(len(fits), 1)
                        self.assertEqual(fits[0][1]["kind"], selected["variant"])
                    self.assertGreater(len(experiment_options(stage, data)), 1)
                    with self.assertRaises(ValueError):
                        experiment_policy(stage, {**selected, "unexpected": True}, data)

    def test_lab_mlp_varies_architecture_and_training_with_fixed_evaluation(self):
        stage = "stage_3_univariate_mlp_3min"
        data = Path("unused")
        first = {"learning_rate": 0.001, "num_layers": 1, "hidden_units": 16, "max_steps": 5000}
        second = {**first, "num_layers": 2, "max_steps": 12000}
        options = parameter_options(stage, data)
        self.assertIn(first, options)
        self.assertIn(second, options)

        policies = [experiment_policy(stage, settings, data, model_parameters=True) for settings in (first, second)]
        self.assertEqual(policies[0]["experimental_protocol"], policies[1]["experimental_protocol"])
        self.assertEqual(policies[0]["experimental_protocol"]["forecast_horizon"], "3min")
        for policy, settings in zip(policies, (first, second), strict=True):
            analysis, model = model_policy(policy, "mlp")
            candidate, = configured_candidates(analysis, model, "mlp")
            self.assertEqual(candidate["granularity"], "1min")
            variant, = configured_mlp_model_variants(model)
            self.assertEqual(variant["num_layers"], settings["num_layers"])
            self.assertEqual(variant["hidden_units"], 16)
            self.assertEqual(model["candidate_settings"][candidate["candidate_label"]]["max_steps"], settings["max_steps"])
            self.assertEqual(learning_rates_for_candidate(candidate, model["learning_rate_grid"], model), [0.001])

        for changes in ({"learning_rate": 0.2}, {"num_layers": True}, {"granularity": "30s"}, {"candidate": "raw"}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "historical experiment values"):
                experiment_policy(stage, {**first, **changes}, data, model_parameters=True)

    def test_lab_uses_selected_exogenous_sensor_set_and_historical_dropout(self):
        stage = "stage_4_multivariate_lstm_3min"
        data = Path("unused")
        selection = {"learning_rate": 0.001, "num_layers": 1, "encoder_dropout": 0.2, "max_steps": 5000}
        policy = experiment_policy(stage, selection, data, model_parameters=True)
        analysis, _ = model_policy(policy, "multivariate_lstm")
        self.assertEqual(analysis["feature_sets"], ["subset_C"])
        variant, = configured_lstm_model_variants(multivariate_lstm_config(analysis))
        self.assertEqual(variant["encoder_dropout"], 0.2)
        self.assertEqual(variant["encoder_n_layers"], 1)
        self.assertEqual(variant["decoder_layers"], 1)

    def test_single_candidate_keeps_raw_data_for_training_scaler(self):
        stage = "stage_3_univariate_exponential_smoothing_3min"
        selection = {"candidate": "1min_d1_smooth_none", "variant": "ses_fixed", "alpha": 0.1}
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            derived = folder / "data" / DATASET / "derived"
            derived.mkdir(parents=True)
            for frequency in ("raw", "30s", "1min"):
                (derived / f"subset_B_{frequency}.csv").write_text(
                    "date,sensor\n2026-01-01 10:00:00,10\n", encoding="utf-8",
                )
            snapshot, _ = stage_data(derived.parents[1], folder / "run", stage, selection)
            policy = experiment_policy(stage, selection, snapshot / DATASET / "derived")
            datasets = load_forecasting_inputs(snapshot / DATASET / "derived", policy, "date")
            self.assertEqual(set(datasets), {"subset_B_raw", "subset_B_1min"})

    def test_summary_requires_one_forecast_per_target_and_excludes_baseline(self):
        stage = "stage_4_arimax_3min"
        with TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "forecasting" / "arimax_forecasts.csv"
            path.parent.mkdir()
            rows = pd.DataFrame({
                "ds": ["t1", "t2", "t2"], "y": [2.0, 4.0, 4.0], "forecast": [1.0, 3.0, 0.0],
                "model": ["ARIMAX", "ARIMAX", "Persistence"], "forecast_output_scale": ["scaled"] * 3,
            })
            rows.to_csv(path, index=False)
            summary = manual_summary(output, stage, stage_policy(stage))
            self.assertEqual(summary["observations"], 2)
            self.assertEqual(summary["metrics"]["mae"], 1.0)
            rows.assign(model="ARIMAX").to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "one scorable forecast"):
                manual_summary(output, stage, stage_policy(stage))
