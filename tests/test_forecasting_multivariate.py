from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from python_scripts.models.arimax import (
    arimax_completed_keys,
    arimax_orders_for_feature_set,
    attach_shifted_arimax_exogenous_features,
    load_arimax_checkpoint,
)
from python_scripts.models.lstm import (
    attach_historical_exogenous_features,
    configured_lstm_model_variants,
    configured_multivariate_feature_sets,
    ensure_feature_set_granularity_dataset,
    learning_rates_for_candidate,
    multivariate_lstm_config,
)
from python_scripts.forecasting.artifacts import resolve_current_stage_output
from python_scripts.forecasting.settings import apply_forecasting_stage_config


class ForecastingMultivariateTests(unittest.TestCase):
    def test_arimax_resumes_only_matching_checkpoint_and_completed_forecasts(self) -> None:
        with TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            config = {"resume_existing_outputs": True}
            policy = {"rolling_max_windows": 120}
            frame = pd.DataFrame({"y": [2.0, 3.0]})
            candidates = [{
                "candidate_label": "d1_none_B",
                "frequency": "1min",
                "horizon_steps": 3,
                "exogenous_columns": ["flow"],
                "scaler_row": {},
                "prepared_frame": frame,
            }]
            paths = [output / "arimax_metrics.csv", output / "arimax_forecasts.csv"]
            scored = {"feature_set": "B", "candidate_label": "d1_none_B", "model": "ARIMAX_p1_d1_q1"}
            incomplete = {**scored, "model": "ARIMAX_p2_d1_q1"}
            metrics = pd.DataFrame([{**scored, "fit_status": "scored"}])

            def write_checkpoint_outputs() -> None:
                metrics.to_csv(paths[0], index=False)
                pd.DataFrame([scored, incomplete]).to_csv(paths[1], index=False)

            write_checkpoint_outputs()
            old_metrics, _ = load_arimax_checkpoint(output, candidates, config, policy, "scaled", True)
            self.assertTrue(old_metrics.empty)

            write_checkpoint_outputs()
            same_metrics, forecasts = load_arimax_checkpoint(output, candidates, config, policy, "scaled", True)
            self.assertEqual(same_metrics["model"].tolist(), [scored["model"]])
            self.assertEqual(forecasts["model"].tolist(), [scored["model"]])

            changed_policy = {"rolling_max_windows": 30}
            old_metrics, _ = load_arimax_checkpoint(output, candidates, config, changed_policy, "scaled", True)
            self.assertTrue(old_metrics.empty)
            self.assertTrue(all(not path.exists() for path in paths))

            write_checkpoint_outputs()
            frame.loc[0, "y"] = 20.0
            old_metrics, _ = load_arimax_checkpoint(output, candidates, config, changed_policy, "scaled", True)
            self.assertTrue(old_metrics.empty)

            write_checkpoint_outputs()
            fresh_config = {"resume_existing_outputs": False}
            old_metrics, _ = load_arimax_checkpoint(output, candidates, fresh_config, changed_policy, "scaled", True)
            self.assertTrue(old_metrics.empty)

    def test_stage4_routes_to_multivariate_lstm_output(self) -> None:
        output = resolve_current_stage_output(
            Path("outputs/chinese_boiler_dataset/current"),
            {"active_stage": "stage_4_multivariate_lstm_3min"},
            skip_forecasting=False,
        )

        self.assertEqual(
            Path("outputs/chinese_boiler_dataset/current/stage_4_multivariate_models/multivariate_lstm"),
            output,
        )

    def test_stage4_routes_to_arimax_output(self) -> None:
        output = resolve_current_stage_output(
            Path("outputs/chinese_boiler_dataset/current"),
            {"active_stage": "stage_4_arimax_3min"},
            skip_forecasting=False,
        )

        self.assertEqual(
            Path("outputs/chinese_boiler_dataset/current/stage_4_multivariate_models/arimax"),
            output,
        )

    def test_stage4_applies_single_multivariate_candidate(self) -> None:
        config = {
            "active_stage": "stage_4_multivariate_lstm_3min",
            "stages": {
                "stage_4_multivariate_lstm_3min": {
                    "forecast_horizon": "3min",
                    "use_selected_candidate_combinations": True,
                    "candidate_selection": "stage_4_multivariate_candidate",
                    "multivariate_settings": {"enabled": True, "lstm": {"enabled": True}},
                }
            },
            "candidate_selections": {
                "stage_4_multivariate_candidate": [
                    {
                        "granularity": "1min",
                        "difference_order": 1,
                        "training_smoothing_window": "none",
                    }
                ]
            },
            "experimental_protocol": {},
            "univariate": {},
            "multivariate": {},
        }

        apply_forecasting_stage_config(config)

        selected = config["multivariate"]["selected_candidate_combinations"]
        self.assertEqual(1, len(selected))
        self.assertEqual("1min", selected[0]["granularity"])
        self.assertEqual(1, selected[0]["difference_order"])

    def test_stage4_arimax_applies_single_multivariate_candidate(self) -> None:
        config = {
            "active_stage": "stage_4_arimax_3min",
            "stages": {
                "stage_4_arimax_3min": {
                    "forecast_horizon": "3min",
                    "use_selected_candidate_combinations": True,
                    "candidate_selection": "stage_4_multivariate_candidate",
                    "multivariate_settings": {"enabled": True, "model_family": "arimax", "arimax": {"enabled": True}},
                }
            },
            "candidate_selections": {
                "stage_4_multivariate_candidate": [
                    {
                        "granularity": "1min",
                        "difference_order": 1,
                        "training_smoothing_window": "none",
                    }
                ]
            },
            "experimental_protocol": {},
            "univariate": {},
            "multivariate": {},
        }

        apply_forecasting_stage_config(config)

        selected = config["multivariate"]["selected_candidate_combinations"]
        self.assertEqual(1, len(selected))
        self.assertEqual("1min", selected[0]["granularity"])
        self.assertEqual(1, selected[0]["difference_order"])

    def test_arimax_feature_set_grids_expand_to_expected_orders(self) -> None:
        config = {
            "grids_by_feature_set": {
                "subset_B": {"p_values": [2, 3, 4, 5], "d_values": [0], "q_values": [1, 2, 3, 4]},
                "subset_C": {"p_values": [1, 2, 3, 4], "d_values": [0], "q_values": [0, 1, 2]},
            }
        }

        subset_b_orders = arimax_orders_for_feature_set(config, "subset_B")
        subset_c_orders = arimax_orders_for_feature_set(config, "subset_C")

        self.assertEqual(16, len(subset_b_orders))
        self.assertIn((2, 0, 1), subset_b_orders)
        self.assertIn((5, 0, 4), subset_b_orders)
        self.assertEqual(12, len(subset_c_orders))
        self.assertIn((1, 0, 0), subset_c_orders)
        self.assertIn((4, 0, 2), subset_c_orders)

    def test_subset_c_granularity_preparation_uses_resampling_policy(self) -> None:
        tmp_dir = Path.cwd() / ".tmp" / "test_stage4_subset_c"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        dates = pd.date_range("2022-01-01 00:00:00", periods=24, freq="5s")
        pd.DataFrame(
            {
                "date": dates,
                "target": np.arange(24, dtype=float),
                "x": np.arange(24, dtype=float),
            }
        ).to_csv(tmp_dir / "subset_C.csv", index=False)

        frame = ensure_feature_set_granularity_dataset(
            datasets={},
            derived_data_dir=tmp_dir,
            feature_set="subset_C",
            granularity="1min",
            granularity_options={"1min": "1min"},
            resampling_policy={
                "timestamp_column": "date",
                "input_frequency": "5s",
                "label": "right",
                "closed": "left",
                "origin": "start",
                "drop_partial_windows": True,
                "default_aggregation": "mean",
                "column_aggregations": {},
            },
            timestamp_column="date",
        )

        self.assertEqual(2, len(frame))
        self.assertTrue((tmp_dir / "subset_C_1min.csv").exists())

    def test_historical_exogenous_features_exclude_date_and_target_and_standardize_train(self) -> None:
        dates = pd.date_range("2022-01-01", periods=8, freq="min")
        candidate = {
            "candidate_label": "1min_d1_smooth_none",
            "granularity": "1min",
            "frequency": "1min",
            "difference_order": 1,
            "transform_name": "first_difference",
            "training_smoothing_window": "none",
            "lookback_steps": 1,
            "horizon_steps": 1,
            "lookback_duration": "3min",
            "horizon_duration": "3min",
            "prepared_frame": pd.DataFrame(
                {
                    "unique_id": "subset_B_1min",
                    "ds": dates,
                    "y": np.arange(8, dtype=float),
                    "y_scaled": np.arange(8, dtype=float),
                    "model_series": np.arange(8, dtype=float),
                    "split": ["train"] * 4 + ["test"] * 4,
                }
            ),
            "scaler_row": {"scaler": "standard", "train_mean": 0.0, "train_std": 1.0},
        }
        feature_frame = pd.DataFrame(
            {
                "date": dates,
                "target": np.arange(8, dtype=float),
                "x1": np.arange(8, dtype=float),
                "x2": np.arange(10, 18, dtype=float),
            }
        )

        enriched = attach_historical_exogenous_features(
            candidate,
            feature_frame,
            feature_set="subset_C",
            target_column="target",
            timestamp_column="date",
            standardize_exogenous=True,
        )

        self.assertEqual(["x1", "x2"], enriched["exogenous_columns"])
        train = enriched["prepared_frame"][enriched["prepared_frame"]["split"] == "train"]
        self.assertAlmostEqual(0.0, float(train["x1"].mean()), places=7)
        self.assertAlmostEqual(0.0, float(train["x2"].mean()), places=7)

    def test_arimax_historical_exogenous_features_shift_by_horizon(self) -> None:
        dates = pd.date_range("2022-01-01", periods=8, freq="min")
        candidate = {
            "candidate_label": "1min_d1_smooth_none",
            "granularity": "1min",
            "frequency": "1min",
            "difference_order": 1,
            "transform_name": "first_difference",
            "training_smoothing_window": "none",
            "lookback_steps": 3,
            "horizon_steps": 3,
            "lookback_duration": "3min",
            "horizon_duration": "3min",
            "prepared_frame": pd.DataFrame(
                {
                    "unique_id": "subset_B_1min",
                    "ds": dates,
                    "y": np.arange(8, dtype=float),
                    "y_scaled": np.arange(8, dtype=float),
                    "model_series": np.arange(8, dtype=float),
                    "split": ["train"] * 4 + ["test"] * 4,
                }
            ),
            "scaler_row": {"scaler": "standard", "train_mean": 0.0, "train_std": 1.0},
        }
        feature_frame = pd.DataFrame(
            {
                "date": dates,
                "target": np.arange(8, dtype=float),
                "x1": np.arange(100, 108, dtype=float),
                "x2": np.arange(200, 208, dtype=float),
            }
        )

        enriched = attach_shifted_arimax_exogenous_features(
            candidate,
            feature_frame,
            feature_set="subset_B",
            target_column="target",
            timestamp_column="date",
            standardize_exogenous=False,
        )
        prepared = enriched["prepared_frame"].sort_values("ds").reset_index(drop=True)

        self.assertEqual(["x1", "x2"], enriched["exogenous_columns"])
        self.assertEqual(pd.Timestamp("2022-01-01 00:03:00"), prepared.loc[0, "ds"])
        self.assertEqual(100.0, float(prepared.loc[0, "x1"]))
        self.assertEqual(200.0, float(prepared.loc[0, "x2"]))
        self.assertEqual("historical_shifted", enriched["exogenous_timing"])

    def test_arimax_exogenous_standardization_uses_train_only_statistics(self) -> None:
        dates = pd.date_range("2022-01-01", periods=8, freq="min")
        candidate = {
            "candidate_label": "1min_d1_smooth_none",
            "granularity": "1min",
            "frequency": "1min",
            "difference_order": 1,
            "transform_name": "first_difference",
            "training_smoothing_window": "none",
            "lookback_steps": 1,
            "horizon_steps": 1,
            "prepared_frame": pd.DataFrame(
                {
                    "unique_id": "subset_B_1min",
                    "ds": dates,
                    "y": np.arange(8, dtype=float),
                    "y_scaled": np.arange(8, dtype=float),
                    "model_series": np.arange(8, dtype=float),
                    "split": ["train"] * 4 + ["test"] * 4,
                }
            ),
            "scaler_row": {"scaler": "standard", "train_mean": 0.0, "train_std": 1.0},
        }
        feature_frame = pd.DataFrame({"date": dates, "target": np.arange(8, dtype=float), "x": np.arange(8, dtype=float)})

        enriched = attach_shifted_arimax_exogenous_features(
            candidate,
            feature_frame,
            feature_set="subset_C",
            target_column="target",
            timestamp_column="date",
            standardize_exogenous=True,
        )
        prepared = enriched["prepared_frame"].sort_values("ds")
        train_shifted = prepared[prepared["split"] == "train"]["x"]

        expected_first_shifted_value = (0.0 - 1.5) / np.std([0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(expected_first_shifted_value, float(train_shifted.iloc[0]), places=7)

    def test_multivariate_lstm_config_uses_hist_exog_policy_without_future_exog(self) -> None:
        config = multivariate_lstm_config(
            {
                "candidate_selection": "stage_4_multivariate_candidate",
                "selected_candidate_combinations": [{"granularity": "1min"}],
                "use_selected_candidate_combinations": True,
                "lstm": {"enabled": True, "learning_rate_grid": [0.01]},
            }
        )

        self.assertTrue(config["use_selected_candidate_combinations"])
        self.assertEqual("stage_4_multivariate_candidate", config["candidate_selection"])
        self.assertEqual([0.01], config["learning_rate_grid"])

    def test_stage4_lstm_grid_resolves_learning_rates_and_dropout_variants(self) -> None:
        config = multivariate_lstm_config(
            {
                "candidate_selection": "stage_4_multivariate_candidate",
                "selected_candidate_combinations": [{"granularity": "1min"}],
                "use_selected_candidate_combinations": True,
                "lstm": {
                    "enabled": True,
                    "learning_rate_grid": [0.01, 0.001],
                    "candidate_settings": {
                        "1min_d1_smooth_none": {
                            "learning_rate_grid": [0.01, 0.001],
                            "min_steps": 5000,
                            "max_steps": 5000,
                        }
                    },
                    "model_variants": [
                        {"name": "dropout_0p0", "encoder_dropout": 0.0},
                        {"name": "dropout_0p1", "encoder_dropout": 0.1},
                        {"name": "dropout_0p2", "encoder_dropout": 0.2},
                    ],
                },
            }
        )
        candidate = {"candidate_label": "1min_d1_smooth_none"}

        self.assertEqual([0.01, 0.001], learning_rates_for_candidate(candidate, [0.01], config))
        self.assertEqual(
            [0.0, 0.1, 0.2],
            [float(variant["encoder_dropout"]) for variant in configured_lstm_model_variants(config)],
        )

    def test_feature_set_configuration_returns_subset_b_and_subset_c(self) -> None:
        self.assertEqual(
            ["subset_B", "subset_C"],
            configured_multivariate_feature_sets({"feature_sets": ["subset_B", "subset_C"]}),
        )

    def test_arimax_resume_keys_only_skip_scored_fits(self) -> None:
        metrics = pd.DataFrame(
            [
                {
                    "feature_set": "subset_B",
                    "candidate_label": "1min_d1_smooth_none_subset_B",
                    "model": "ARIMAX_p2_d0_q1",
                    "p": 2,
                    "d": 0,
                    "q": 1,
                    "fit_status": "scored",
                },
                {
                    "feature_set": "subset_C",
                    "candidate_label": "1min_d1_smooth_none_subset_C",
                    "model": "ARIMAX_p1_d0_q0",
                    "p": 1,
                    "d": 0,
                    "q": 0,
                    "fit_status": "failed",
                },
            ]
        )

        keys = arimax_completed_keys(metrics)

        self.assertIn(("subset_B", "1min_d1_smooth_none_subset_B", "ARIMAX_p2_d0_q1", 2, 0, 1), keys)
        self.assertNotIn(("subset_C", "1min_d1_smooth_none_subset_C", "ARIMAX_p1_d0_q0", 1, 0, 0), keys)


if __name__ == "__main__":
    unittest.main()
