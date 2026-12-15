from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from python_scripts.models.arimax.arimax import (
    attach_shifted_arimax_exogenous_features,
    forecast_arimax_rolling_candidate,
)
from python_scripts.models.helpers import (
    build_prepared_windows,
    build_rolling_persistence_baseline,
    build_transformed_mlp_frame,
    contiguous_history_at,
)
from python_scripts.models.mlp import build_neural_mlp_test_forecast
from python_scripts.preprocessing import change_granularity, load_repaired_boiler_frame


class TemporalIntegrityTests(TestCase):
    def setUp(self) -> None:
        self.dates = pd.date_range(datetime(2026, 1, 1, 10), periods=10, freq="min")
        self.target = pd.DataFrame({
            "ds": self.dates,
            "y": range(100, 110),
            "model_series": 1.0,
            "split": ["train"] * 5 + ["test"] * 5,
        })
        self.candidate = {
            "candidate_label": "probe",
            "granularity": "1min",
            "frequency": "1min",
            "horizon_steps": 3,
            "difference_order": 1,
            "prepared_frame": self.target,
            "scaler_row": {"scaler": "standard", "train_mean": 0.0, "train_std": 1.0},
            "test_windows": {"target_dates": pd.Series([self.dates[-1]])},
        }
        self.sensors = pd.DataFrame({"date": self.dates, "target": self.target["y"], "control": range(10)})

    def test_arimax_forecast_ignores_target_and_sensor_values_after_issuance(self) -> None:
        cutoff = self.dates[-4]
        altered_target = self.target.copy()
        altered_target.loc[altered_target.ds > cutoff, "y"] += 50.0
        altered_sensors = self.sensors.copy()
        altered_sensors.loc[altered_sensors.date > cutoff, "control"] += 500

        with patch("python_scripts.models.arimax.arimax.StatsForecast") as backend:
            def forecast(df: pd.DataFrame, h: int, X_df: pd.DataFrame) -> pd.DataFrame:
                self.assertEqual(df["ds"].max(), cutoff)
                self.assertEqual(h, 3)
                self.assertEqual(X_df["control"].tolist(), [4, 5, 6])
                return X_df[["ds"]].assign(probe=1.0)

            backend.return_value.forecast.side_effect = forecast
            for observations, sensors, expected_actual in (
                (self.target, self.sensors, 109.0),
                (altered_target, altered_sensors, 159.0),
            ):
                candidate = attach_shifted_arimax_exogenous_features(
                    {**self.candidate, "prepared_frame": observations},
                    sensors, "subset_B", "target", "date", False,
                )
                forecasts = forecast_arimax_rolling_candidate(
                    candidate, (1, 0, 0), "probe", {}, {"rolling_max_windows": 1}, "original",
                )
                row = forecasts.iloc[0]
                self.assertEqual(row["issued_at"], cutoff)
                self.assertEqual(row["ds"], self.dates[-1])
                self.assertEqual(row["forecast"], 109.0)
                self.assertEqual(row["y"], expected_actual)

    def test_arimax_exogenous_alignment_uses_elapsed_time_with_a_gap(self) -> None:
        candidate = attach_shifted_arimax_exogenous_features(
            self.candidate, self.sensors.drop(index=5), "subset_B", "target", "date", False,
        )
        exog = candidate["future_exogenous"]
        self.assertNotIn(self.dates[8], exog.index)
        self.assertEqual(exog.at[self.dates[9], "control"], 6)

    def test_rolling_persistence_skips_a_missing_cutoff(self) -> None:
        forecasts = build_rolling_persistence_baseline(
            self.target.drop(index=6), self.candidate, pd.Series([self.dates[-1]]), "original", "persistence",
        )
        self.assertTrue(forecasts.empty)

    def test_history_restarts_after_a_gap_and_ends_at_issuance(self) -> None:
        observations = self.target.drop(index=3)
        history = contiguous_history_at(observations, self.dates[6], pd.Timedelta(minutes=1))
        self.assertEqual(history["ds"].tolist(), list(self.dates[4:7]))
        self.assertTrue(contiguous_history_at(observations, self.dates[3], pd.Timedelta(minutes=1)).empty)

    def test_neural_path_rejects_missing_issue_time_and_incomplete_steps(self) -> None:
        path = pd.DataFrame({"ds": self.dates[-3:], "cutoff": self.dates[-4], "probe": 1.0})
        with self.assertRaisesRegex(ValueError, "issue time"):
            build_neural_mlp_test_forecast(path.drop(columns="cutoff"), "probe", self.candidate)
        self.assertTrue(build_neural_mlp_test_forecast(path.drop(index=1), "probe", self.candidate).empty)
        forecast = build_neural_mlp_test_forecast(path, "probe", self.candidate).iloc[0]
        self.assertEqual(forecast["issued_at"], self.dates[-4])
        self.assertEqual(forecast["forecast"], 109.0)

    def test_neural_windows_and_differences_restart_after_a_gap(self) -> None:
        frame = self.target.assign(split="test", y_scaled=self.target["y"]).drop(index=4)
        transformed = build_transformed_mlp_frame(frame, 1, "1min")
        self.assertTrue(pd.isna(transformed.at[5, "model_series"]))
        windows = build_prepared_windows(transformed, "test", 2, 1, "1min")
        self.assertEqual(list(windows["target_dates"]), [self.dates[3], self.dates[8], self.dates[9]])

    def test_autoreg_repair_matches_the_same_timestamp_even_when_rows_are_reordered(self) -> None:
        with TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            (directory / "data.csv").write_text("date,sensor\n2026-01-01 10:00,\n2026-01-01 10:01,42\n")
            repaired = directory / "data_AutoReg.csv"
            repaired.write_text("date,sensor\n2026-01-01 10:01,99\n2026-01-01 10:00,20\n")
            self.assertEqual(load_repaired_boiler_frame(directory)["sensor"].tolist(), [20, 42])
            repaired.write_text("date,sensor\n2026-01-01 10:01,99\n2026-01-01 10:02,20\n")
            with self.assertRaisesRegex(ValueError, "same timestamps"):
                load_repaired_boiler_frame(directory)

    def test_resampling_requires_labels_at_the_end_of_each_bin(self) -> None:
        with self.assertRaisesRegex(ValueError, "right-labelled"):
            change_granularity(self.sensors, "1min", "date", {"label": "left"})
