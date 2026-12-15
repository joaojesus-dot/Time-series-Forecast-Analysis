"""Behavioral checks for timing, missing data, event accounting, and reproducibility."""

from __future__ import annotations

import json
import socket
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from python_scripts.replay.demo import write_results
from python_scripts.replay.core import (
    Decision, Event, Observation, Protocol, ReplayEngine, event_metrics,
    regular_grid, run_experiment, within_block,
)
from python_scripts.replay.demo import synthetic_sample


class CpuReplayTests(unittest.TestCase):
    def setUp(self):
        self.observations, self.events = synthetic_sample()
        self.protocol = Protocol()

    def test_sample_and_artifacts_are_byte_reproducible_offline(self):
        with patch.object(socket, "socket", side_effect=AssertionError("Network access attempted")):
            first = run_experiment(self.observations, self.events)
            second = run_experiment(*synthetic_sample())
            with tempfile.TemporaryDirectory() as temporary:
                left, right = Path(temporary) / "left", Path(temporary) / "right"
                write_results(first, left, 20261109)
                write_results(second, right, 20261109)
                self.assertEqual(sorted(p.name for p in left.iterdir()), sorted(p.name for p in right.iterdir()))
                for path in left.iterdir():
                    self.assertEqual(path.read_bytes(), (right / path.name).read_bytes(), path.name)
                self.assertEqual(json.loads((left / "manifest.json").read_text())["seed"], 20261109)
        self.assertNotEqual(self.observations, synthetic_sample(11)[0])

    def test_future_values_and_missingness_cannot_rewrite_issued_outputs(self):
        original = run_experiment(self.observations, self.events)
        # A normal point, an active event, and an explicit data gap.
        for index in (560, 605, 673):
            with self.subTest(index=index):
                cutoff = self.observations[index].at
                changed = [row if row.at <= cutoff else replace(row, value_c=None if i % 2 else -999.0)
                           for i, row in enumerate(self.observations)]
                altered = run_experiment(changed, self.events)
                prefix = run_experiment(self.observations[:index + 1], self.events)
                for other in (altered, prefix):
                    self.assertEqual(original["metrics"]["threshold_c"], other["metrics"]["threshold_c"])
                    self.assertEqual([f for f in original["forecasts"] if f.issued_at <= cutoff],
                                     [f for f in other["forecasts"] if f.issued_at <= cutoff])
                    self.assertEqual([d for d in original["decisions"] if d.target_at <= cutoff],
                                     [d for d in other["decisions"] if d.target_at <= cutoff])

    def test_labels_do_not_enter_forecaster_or_detector(self):
        labelled = run_experiment(self.observations, self.events)
        unlabelled = run_experiment(self.observations, [])
        self.assertEqual(labelled["forecasts"], unlabelled["forecasts"])
        self.assertEqual(labelled["decisions"], unlabelled["decisions"])

    def test_horizon_is_exactly_three_minutes_and_forecast_is_last_value(self):
        result = run_experiment(self.observations, self.events)
        observed = {row.at: row.value_c for row in self.observations}
        for forecast in result["forecasts"]:
            self.assertEqual((forecast.target_at - forecast.issued_at).total_seconds(), 180)
            self.assertEqual(forecast.forecast_c, observed[forecast.issued_at])
        last = result["forecasts"][-1]
        self.assertGreater(last.target_at, self.observations[-1].at)
        self.assertFalse(hasattr(last, "observed_c"))

    def test_calibration_is_held_before_test_and_boundary_targets_are_purged(self):
        result = run_experiment(self.observations, self.events)
        calibration = within_block(result["decisions"], self.protocol.train_end, self.protocol.validation_end)
        self.assertEqual(len(calibration), 174)
        self.assertTrue(all(row.issued_at >= self.protocol.train_end and row.target_at < self.protocol.validation_end
                            for row in calibration))
        for row in result["decisions"]:
            if row.target_at < self.protocol.validation_end:
                self.assertIsNone(row.threshold_c)
                self.assertIsNone(row.alert)
        changed = [row if row.at < self.protocol.validation_end else replace(row, value_c=1e9)
                   for row in self.observations]
        self.assertEqual(result["metrics"]["threshold_c"], run_experiment(changed, [])["metrics"]["threshold_c"])

    def test_normal_event_and_gap_have_explicit_behavior(self):
        result = run_experiment(self.observations, self.events)
        decisions = result["decisions"]
        self.assertIs(decisions[560].alert, False)
        event_alerts = [row for row in decisions if self.events[0].start_at <= row.target_at < self.events[0].end_at
                        and row.alert is True]
        self.assertTrue(event_alerts)
        self.assertLessEqual((event_alerts[0].target_at - self.events[0].start_at).total_seconds(), 60)
        for index in range(672, 678):
            self.assertEqual(decisions[index].status, "missing_observation")
            self.assertIsNone(decisions[index].alert)
        for index in range(678, 684):
            self.assertEqual(decisions[index].status, "missing_forecast")
            self.assertIsNone(decisions[index].alert)
        self.assertEqual(decisions[684].status, "warming_up")
        self.assertEqual(decisions[685].status, "warming_up")
        self.assertEqual(decisions[686].status, "ok")

    def test_two_of_three_requires_a_complete_valid_window(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        protocol = Protocol(train_end=start - timedelta(hours=2), validation_end=start - timedelta(hours=1))
        engine = ReplayEngine(protocol, 1.0)
        decisions = []
        for i, value in enumerate([0.] * 6 + [3., 3., 3., None, 3.]):
            _, decision = engine.advance(Observation(start + timedelta(seconds=30 * i), value))
            decisions.append(decision)
        self.assertIsNone(decisions[6].alert)
        self.assertIsNone(decisions[7].alert)
        self.assertIs(decisions[8].alert, True)
        self.assertIsNone(decisions[9].alert)
        self.assertEqual(decisions[10].status, "warming_up")

    def test_missing_timestamps_are_explicit_and_invalid_input_is_rejected(self):
        start = self.observations[0].at
        regular = regular_grid([Observation(start, 1.), Observation(start + timedelta(seconds=90), 2.)], 30)
        self.assertEqual([row.value_c for row in regular], [1., None, None, 2.])
        for values in ([Observation(start, 1.), Observation(start, 2.)],
                       [Observation(start, 1.), Observation(start + timedelta(seconds=31), 2.)],
                       [Observation(start, float("nan"))],
                       [Observation(datetime(2026, 1, 1), 1.)], []):
            with self.subTest(values=values), self.assertRaises(ValueError):
                regular_grid(values, 30)

    def test_events_are_counted_once_and_false_rate_uses_normal_exposure(self):
        start = self.protocol.validation_end
        decisions = [Decision(start + timedelta(seconds=30 * i), start - timedelta(minutes=3),
                              0., 0., 0., 0., 1., bool(alert), alert, "ok")
                     for i, alert in enumerate([False, True, True, False, True, True])]
        events = [Event("known", start, start + timedelta(seconds=120), "known event")]
        metrics, rows = event_metrics(decisions, events, self.protocol)
        self.assertEqual(metrics["events_detected"], 1)
        self.assertEqual(metrics["alert_episodes"], 2)
        self.assertEqual(metrics["false_alert_episodes"], 1)
        self.assertEqual(rows[0]["detection_delay_seconds"], 30)
        self.assertEqual(metrics["normal_evaluable_hours"], 60 / 3600)
        self.assertEqual(metrics["false_alert_episodes_per_normal_hour"], 60)

    def test_no_usable_calibration_errors_fails_clearly(self):
        missing = [replace(row, value_c=None) if self.protocol.train_end <= row.at < self.protocol.validation_end else row
                   for row in self.observations]
        with self.assertRaisesRegex(ValueError, "calibration"):
            run_experiment(missing, self.events)


if __name__ == "__main__":
    unittest.main()
