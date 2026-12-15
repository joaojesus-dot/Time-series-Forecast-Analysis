from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from python_scripts.forecasting.artifacts import (
    ForecastingOutputPaths,
    read_arimax_baseline,
    write_arimax_baseline,
    write_forecasting_summary_tables,
)
from python_scripts.plots.refresh import refresh_stage4_arimax_plots
from python_scripts.forecasting.runs import archive_forecasting_run
from python_scripts.orchestrator import load_forecasting_config, parse_args
from python_scripts.reports import forecasting_suite, write_experiment_plan


class ForecastingArtifactTests(TestCase):
    def test_experiment_plan_uses_effective_model_family(self) -> None:
        with TemporaryDirectory() as temp_dir:
            plan = Path(temp_dir) / "experiment_plan.md"
            stages = (
                ("stage_4_arimax_3min", "## ARIMAX", "## Univariate MLP"),
                ("stage_1_mlp_screening_1step", "## Univariate MLP", "## ARIMAX"),
            )
            for stage, expected_heading, disabled_heading in stages:
                with self.subTest(stage=stage):
                    config = load_forecasting_config(parse_args(["--forecasting-stage", stage]))
                    write_experiment_plan(plan, "temperature", config, {"input_frequency": "5s"})
                    text = plan.read_text(encoding="utf-8")
                    self.assertIn(stage, text)
                    self.assertIn(expected_heading, text)
                    self.assertNotIn(disabled_heading, text)
                    self.assertNotIn("MLP training run count", text)
            config = load_forecasting_config(parse_args(["--forecasting-stage", "stage_4_arimax_3min"]))
            write_experiment_plan(plan, "temperature", config, {"input_frequency": "5s"})
            self.assertIn("rolling_max_windows", plan.read_text(encoding="utf-8"))

    def test_arimax_plot_refresh_uses_the_run_baseline_and_supports_legacy_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            stage = Path(temp_dir)
            forecasts = stage / "forecasting"
            forecasts.mkdir()
            (forecasts / "arimax_metrics.csv").write_text(
                "model,feature_set,fit_status,r2,rmse,mae\nARIMAX,subset_C,scored,0.9,0.2,0.1\n",
                encoding="utf-8",
            )
            legacy_config = {"r2": 0.8}
            legacy = read_arimax_baseline(forecasts, legacy_config)
            self.assertEqual(legacy["r2"], 0.8)
            self.assertIn("legacy", legacy["source"])

            saved = write_arimax_baseline(forecasts, {"r2": 0.846}, "stage_4_arimax_3min")
            with patch("python_scripts.plots.refresh.write_stage4_arimax_plots") as plot:
                refresh_stage4_arimax_plots(stage, stage / "plots", {"r2": 0.99})
            self.assertEqual(plot.call_args.kwargs["baseline"], saved)

    def test_archive_contains_only_latest_summary_csvs_and_workbook(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = ForecastingOutputPaths(*(root / name for name in ("forecasting", "reports", "plots", "tables")))
            summary = paths.tables / "forecasting_summary"
            frame = pd.DataFrame({"mae": [0.2]})
            write_forecasting_summary_tables(summary, {"univariate": {"mlp_test_comparison": frame}})
            write_forecasting_summary_tables(summary, {"univariate": {"arima_metrics": frame}})

            with patch("python_scripts.forecasting.runs.write_historical_model_metric_plots"):
                archive_forecasting_run(root / "history", {"run_id": "arima"}, {}, paths, pd.DataFrame(), pd.DataFrame())

            archived_tables = root / "history/arima/tables"
            self.assertEqual(
                [path.name for path in (archived_tables / "forecasting_summary").glob("*.csv")],
                ["univariate_arima_metrics.csv"],
            )
            with pd.ExcelFile(archived_tables / "forecasting_summary.xlsx") as workbook:
                self.assertEqual(workbook.sheet_names, ["univariate_arima_metrics"])

            write_forecasting_summary_tables(summary, {})
            self.assertFalse(list(summary.glob("*.csv")))
            self.assertFalse(summary.with_suffix(".xlsx").exists())

    def test_report_reuses_existing_comparison_and_catalog(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results = {}
            comparison = {
                "model_comparison": forecasting_suite.build_forecasting_comparison_frame(results),
                "model_catalog": forecasting_suite.build_forecasting_model_catalog(results),
            }
            policy = {"experimental_protocol": {
                "forecast_horizon": "3min",
                "lookback_window": "30min",
                "target_granularities": ["1min"],
            }}
            forecasting_suite.write_forecasting_report_suite(root / "direct", "target", policy, results)
            with (
                patch.object(forecasting_suite, "build_forecasting_comparison_frame") as build_comparison,
                patch.object(forecasting_suite, "build_forecasting_model_catalog") as build_catalog,
            ):
                forecasting_suite.write_forecasting_report_suite(root / "reuse", "target", policy, {"comparison": comparison})
            build_comparison.assert_not_called()
            build_catalog.assert_not_called()
            for report in ("overview.md", "model_comparison.md"):
                self.assertEqual((root / "reuse" / report).read_bytes(), (root / "direct" / report).read_bytes())
