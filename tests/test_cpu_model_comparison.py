"""Timing and fairness checks, plus small real-backend CPU tests."""
import importlib.util
import tempfile
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from python_scripts.replay.comparison import paired_errors, summarize
from python_scripts.replay.core import Forecast, Protocol, run_experiment
from python_scripts.replay.demo import synthetic_sample
from python_scripts.models.replay import FittedForecaster, configure_cpu, historical_specs, history_at, issue_at


class ComparisonProtocolTests(unittest.TestCase):
    def setUp(self):
        self.observations, self.events = synthetic_sample()
        self.protocol = Protocol()
        self.baseline = run_experiment(self.observations, self.events)

    def test_comparison_excludes_unshared_targets_for_both_models(self):
        common, scores = paired_errors({
            'persistence': {'a': (10, 8), 'b': (20, 22), 'excluded': (0, 1000)},
            'model': {'a': (10, 9), 'b': (20, 19)}})
        self.assertEqual(common, {'a', 'b'})
        self.assertEqual(scores['persistence']['paired_test_mae_c'], 2.)
        self.assertEqual(scores['model']['paired_test_mae_c'], 1.)
        self.assertEqual(scores['model']['mae_skill_vs_persistence'], .5)

    def test_comparison_rejects_inconsistent_observations(self):
        with self.assertRaisesRegex(ValueError, 'observed'):
            paired_errors({'persistence': {'a': (10, 8)}, 'model': {'a': (20, 8)}})

    def test_injected_model_forecasts_are_used_and_calibrated_before_test(self):
        ledger = [replace(row, forecast_c=row.forecast_c+.75) for row in self.baseline['forecasts']
                  if row.issued_at >= self.protocol.train_end]
        original = run_experiment(self.observations, self.events, issued_forecasts=ledger, model_name='adapter')
        altered_values = [row if row.at < self.protocol.validation_end else replace(row, value_c=-999.)
                          for row in self.observations]
        altered = run_experiment(altered_values, [], issued_forecasts=ledger, model_name='adapter')
        self.assertEqual(original['metrics']['threshold_c'], altered['metrics']['threshold_c'])
        self.assertIsNone(original['metrics']['training_mae_c'])
        self.assertEqual(original['metrics']['model'], 'adapter')
        at = self.observations[570].at
        baseline = next(row for row in self.baseline['decisions'] if row.target_at == at)
        model = next(row for row in original['decisions'] if row.target_at == at)
        self.assertAlmostEqual(model.forecast_c, baseline.forecast_c+.75)
        self.assertNotEqual(original['metrics']['threshold_c'], self.baseline['metrics']['threshold_c'])

    def test_external_ledger_cannot_bypass_horizon_finiteness_or_availability(self):
        ledger = self.baseline['forecasts']
        bad = [ledger + [ledger[0]],
               [replace(ledger[0], target_at=ledger[0].target_at+timedelta(seconds=30))] + ledger[1:],
               [replace(ledger[0], forecast_c=float('nan'))] + ledger[1:],
               ledger + [Forecast(self.observations[672].at, self.observations[672].at+timedelta(minutes=3), 1.)]]
        for values in bad:
            with self.subTest(first=values[0]), self.assertRaises(ValueError):
                run_experiment(self.observations, self.events, issued_forecasts=values)

    def test_gap_discards_old_history_and_never_reads_a_future_row(self):
        self.assertEqual(history_at(self.observations, 673), [])
        self.assertEqual(len(history_at(self.observations, 680)), 3)
        self.assertEqual(len(history_at(self.observations, 683)), 6)
        self.assertEqual(history_at(self.observations, 560), history_at(self.observations[:561], 560))

    def test_changing_future_ledger_entries_does_not_rewrite_decisions(self):
        cutoff = self.observations[605].at
        ledger = self.baseline['forecasts']
        changed = [row if row.issued_at <= cutoff else replace(row, forecast_c=-999.) for row in ledger]
        altered = run_experiment(self.observations, self.events, issued_forecasts=changed)
        self.assertEqual([row for row in self.baseline['decisions'] if row.target_at <= cutoff],
                         [row for row in altered['decisions'] if row.target_at <= cutoff])

    def test_alert_persisting_after_an_event_retains_false_alert_time(self):
        event = self.events[0]
        sticky = {**self.baseline, 'decisions': [
            replace(row,alert=(event.start_at <= row.target_at < event.end_at+timedelta(minutes=3)))
            if row.alert is not None else row for row in self.baseline['decisions']]}
        rows,_ = summarize({'persistence':self.baseline,'sticky':sticky},self.protocol)
        result = next(row for row in rows if row['model']=='sticky')
        self.assertEqual(result['common_false_alert_episodes'],0)
        self.assertEqual(result['common_normal_alert_minutes'],3.)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional CPU model environment required')
class RealCpuAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_cpu(1)
        cls.observations, cls.events = synthetic_sample()
        cls.protocol = Protocol()
        cls.training = [row for row in cls.observations if row.at < cls.protocol.train_end]
        cls.specifications = {spec.name: spec for spec in historical_specs(2)}

    def test_historical_architecture_variants_and_cpu_overrides(self):
        specs = self.specifications
        self.assertEqual(set(specs), {'arima','ses','holt','auto_ets','mlp_6','mlp_16','lstm_1','lstm_2'})
        self.assertEqual(specs['mlp_6'].settings['num_layers'], 2)
        self.assertEqual(specs['mlp_16'].settings['hidden_size'], 16)
        self.assertEqual(specs['lstm_2'].settings['encoder_n_layers'], 2)
        for name in ('mlp_6','mlp_16','lstm_1','lstm_2'):
            self.assertEqual(specs[name].settings['accelerator'], 'cpu')
            self.assertEqual(specs[name].settings['learning_rate'], .01)
            self.assertEqual(specs[name].settings['dataloader_kwargs']['num_workers'], 0)

    def test_fitting_refuses_validation_or_test_rows(self):
        with self.assertRaisesRegex(ValueError, 'training timestamps'):
            FittedForecaster(self.specifications['arima'], self.protocol, self.observations[:361])

    def test_real_arima_forward_freezes_coefficients_and_ignores_future(self):
        fitted = FittedForecaster(self.specifications['arima'], self.protocol, self.training)
        before = dict(fitted.backend.model_['coef'])
        future = [row if i <= 560 else replace(row, value_c=-999.) for i,row in enumerate(self.observations)]
        with patch.object(fitted.backend, 'fit', side_effect=AssertionError('Refit during evaluation')):
            first = issue_at(fitted, self.observations, 560)
            second = issue_at(fitted, future, 560)
        self.assertEqual(first, second)
        self.assertEqual(before, fitted.backend.model_['coef'])

    def test_real_neural_weights_stay_on_cpu_and_prediction_does_not_refit(self):
        for name in ('mlp_6', 'lstm_1'):
            with self.subTest(model=name):
                fitted = FittedForecaster(self.specifications[name], self.protocol, self.training)
                model = fitted.backend.models[0]
                before = {key: tensor.clone() for key,tensor in model.state_dict().items()}
                with patch.object(fitted.backend, 'fit', side_effect=AssertionError('Refit during evaluation')):
                    first = issue_at(fitted, self.observations, 560)
                    second = issue_at(fitted, self.observations[:561], 560)
                self.assertEqual(first, second)
                self.assertEqual({parameter.device.type for parameter in model.parameters()}, {'cpu'})
                self.assertTrue(all(before[key].equal(value) for key,value in model.state_dict().items()))
                self.assertLess(fitted.training_end_at, self.protocol.train_end)

    def test_recovered_plot_exports_work_without_modifying_archived_stage_one(self):
        import pandas as pd
        from python_scripts.plots import write_test_comparison_plots, write_univariate_comparison_plots
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = pd.DataFrame({'granularity': ['30s']*3, 'candidate_label': ['cpu']*3,
                                  'ds': pd.date_range('2026-01-01',periods=3,freq='30s'),
                                  'y': [1.,2.,3.], 'forecast': [1.,1.,2.]})
            write_test_comparison_plots(frame, root)
            self.assertEqual(len(list(root.rglob('*.png'))), 1)
            empty = pd.DataFrame()
            write_univariate_comparison_plots(empty, empty, empty, empty, root)


if __name__ == '__main__':
    unittest.main()
