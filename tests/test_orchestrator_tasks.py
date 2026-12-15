from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from python_scripts.forecasting.artifacts import write_arimax_baseline
from python_scripts.orchestrator import load_forecasting_config, main, parse_args


class OrchestratorTaskTests(TestCase):
    def test_stage4_comparison_uses_saved_metrics_and_keeps_old_report_when_an_input_is_missing(self) -> None:
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            stage = output_dir / "chinese_boiler_dataset/current/stage_4_multivariate_models"
            report = stage / "model_comparison/stage4_multivariate_model_comparison.md"
            report.parent.mkdir(parents=True)
            report.write_text("existing report", encoding="utf-8")
            args = [
                "orchestrator", "--output-dir", str(output_dir), "--plots-only",
                "--forecasting-stage", "stage_4_multivariate_model_comparison",
            ]
            with patch("sys.argv", args), self.assertRaises(FileNotFoundError):
                main()
            self.assertEqual(report.read_text(encoding="utf-8"), "existing report")

            lstm = stage / "multivariate_lstm/forecasting/multivariate_lstm_metrics.csv"
            arimax = stage / "arimax/forecasting/arimax_metrics.csv"
            for path in (lstm, arimax):
                path.parent.mkdir(parents=True)
            lstm.write_text(
                "model,feature_set,r2,rmse,mae\nLSTM,subset_B,0.81,0.4,0.3\nLSTM,subset_C,0.81,0.5,0.4\n",
                encoding="utf-8",
            )
            arimax.write_text(
                "model,feature_set,r2,rmse,mae,fit_status\nARIMAX,subset_B,0.92,0.2,0.1,scored\n"
                "ARIMAX,subset_C,0.90,0.3,0.2,scored\nARIMAX,subset_C,0.99,0.1,0.1,failed\n",
                encoding="utf-8",
            )
            write_arimax_baseline(arimax.parent, {"r2": 0.77}, "stage_4_arimax_3min")

            with patch("sys.argv", args):
                self.assertEqual(main(), 0)
            rendered = report.read_text(encoding="utf-8")
            self.assertIn("The highest recorded R2 is", rendered)
            self.assertIn("`ARIMAX` with `subset_B`", rendered)
            self.assertIn("0.770", rendered)
            self.assertTrue(report.with_name("stage4_multivariate_best_metrics.csv").is_file())
            subsets = report.with_name("stage4_subset_comparison.csv")
            self.assertIn("Multivariate LSTM,0.81,0.81,0.0,0.4,0.5,subset_B", subsets.read_text(encoding="utf-8"))

    def test_plot_only_keeps_existing_derived_data(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            output_dir = root / "outputs"
            derived = data_dir / "chinese_boiler_dataset" / "derived" / "subset_B_1min.csv"
            derived.parent.mkdir(parents=True)
            derived.write_text("date,value\n2026-01-01,10\n", encoding="utf-8")
            status = output_dir / "chinese_boiler_dataset/current/run_status.txt"
            summary = status.parent / "stage_0_preprocessing/tables/pre_forecasting_summary/target_correlations.csv"
            summary.parent.mkdir(parents=True)
            summary.write_text(
                "granularity,variable,correlation,abs_correlation\n1min,temperature,0.8,0.8\n",
                encoding="utf-8",
            )
            args = [
                "orchestrator", "--data-dir", str(data_dir), "--output-dir", str(output_dir),
                "--skip-forecasting", "--plots-only",
            ]

            with patch("sys.argv", args):
                self.assertEqual(main(), 0)

            self.assertEqual(derived.read_text(encoding="utf-8"), "date,value\n2026-01-01,10\n")
            self.assertIn("finished plot-only refresh", status.read_text(encoding="utf-8"))
            plot = status.parent / ("stage_0_preprocessing/plots/pre_forecasting/"
                                    "target_correlations/1min_target_correlation_barplot.png")
            self.assertTrue(plot.is_file())

    def test_neural_plot_only_refresh_reuses_saved_training_history(self) -> None:
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            stage = output_dir / "chinese_boiler_dataset/current/stage_1_screening"
            history = stage / "forecasting/mlp_training_history.csv"
            history.parent.mkdir(parents=True)
            history.write_text(
                "granularity,candidate_label,learning_rate_init,step,train_loss,best_train_loss\n"
                "1min,1min_d1_smooth_none,0.01,1,0.5,0.5\n"
                "1min,1min_d1_smooth_none,0.01,2,0.25,0.25\n",
                encoding="utf-8",
            )
            args = [
                "orchestrator", "--output-dir", str(output_dir), "--plots-only",
                "--forecasting-stage", "stage_1_mlp_screening_1step",
            ]

            with patch("sys.argv", args):
                self.assertEqual(main(), 0)

            self.assertTrue(any((stage / "plots").rglob("training_summary.png")))

    def test_plot_only_reports_missing_summary_as_failed(self) -> None:
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            args = ["orchestrator", "--output-dir", str(output_dir), "--skip-forecasting", "--plots-only"]
            with patch("sys.argv", args), self.assertRaisesRegex(FileNotFoundError, "target_correlations.csv"):
                main()

            status = output_dir / "chinese_boiler_dataset/current/run_status.txt"
            self.assertIn("failed plot-only refresh", status.read_text(encoding="utf-8"))

    def test_missing_raw_input_preserves_derived_data_and_old_layout(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            output_dir = root / "outputs"
            dataset = data_dir / "chinese_boiler_dataset"
            derived = dataset / "derived" / "subset_B_1min.csv"
            derived.parent.mkdir(parents=True)
            derived.write_text("existing work", encoding="utf-8")
            (dataset / "data.csv").touch()
            old_report = output_dir / "chinese_boiler_dataset/data_quality.md"
            old_report.parent.mkdir(parents=True)
            old_report.write_text("previous report", encoding="utf-8")
            args = ["orchestrator", "--data-dir", str(data_dir), "--output-dir", str(output_dir), "--skip-forecasting"]

            with patch("sys.argv", args), self.assertRaisesRegex(FileNotFoundError, "data_AutoReg.csv"):
                main()

            self.assertEqual(derived.read_text(encoding="utf-8"), "existing work")
            self.assertEqual(old_report.read_text(encoding="utf-8"), "previous report")
            self.assertFalse((old_report.parent / "current").exists())

    def test_cli_stage_is_normalized_before_lookup(self) -> None:
        config = load_forecasting_config(parse_args(["--forecasting-stage", " stage_4_arimax_3min "]))

        self.assertEqual(config["active_stage"], "stage_4_arimax_3min")
        self.assertEqual(config["experimental_protocol"]["forecast_horizon"], "3min")
