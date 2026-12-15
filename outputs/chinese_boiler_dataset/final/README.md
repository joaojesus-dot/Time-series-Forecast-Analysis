# Final historical run

The project forecasts the upper-right furnace chamber temperature three minutes ahead (sensor `TE_8313B.AV_0#`). These results use the original historical evaluation period, which also informed model selection. Use later unseen observations for an independent assessment.

The following charts document the main decisions in the project. The run manifest records the data and code provenance.

## 0 · Can the boiler series be used for forecasting?

- [missing value repair map](stage_0_preprocessing/plots/pre_forecasting/data_trust_and_aggregation/missing_value_repair_map.png) · Shows where repaired observations enter the analysis.
- [aggregation overlay raw 30s 1min](stage_0_preprocessing/plots/pre_forecasting/data_trust_and_aggregation/aggregation_overlay_raw_30s_1min.png) · Shows what the 30-second and 1-minute aggregations retain or smooth out.

## 1 · Which preprocessing candidates should advance?

- [Smoothing and one-step forecast error](stage_1_screening/plots/smoothing_and_one_step_mae.png) explains why the retained candidates use no smoothing. Each comparison stays within one cadence.

## 2 · What changes at three minutes?

- [defense r2 by horizon](stage_2_horizon_impact/comparison/metrics/defense_r2_by_horizon.png) · Shows how the move to a shared three-minute horizon changes the scores and favours the one-minute candidate.
- [defense 1min 1min d1 smooth none forecast window](stage_2_horizon_impact/comparison/forecast_windows/defense_1min_1min_d1_smooth_none_forecast_window.png) · Shows what the horizon change looks like in the actual trace for the candidate carried forward.

## 3 · Which univariate family is worth taking forward?

- [stage3 univariate r2 by model family](stage_3_advanced_models/model_comparison/stage3_univariate_r2_by_model_family.png) · Shows the strongest recorded univariate scores by family and cadence. ARIMA led at one minute in this historical review.

## 4 · Do historical sensors improve on persistence?

- [subset c arimax vs persistence](stage_4_multivariate_models/model_comparison/subset_c_arimax_vs_persistence.png) · Compares the selected ARIMAX and persistence on the same recorded issue and target times.

## 5 · What does replay show at each timestamp?

- [boiler replay](stage_5_replay/boiler_replay.png) · Follows the persistence forecasts and their errors as real boiler observations arrive.

## Read the results

- The ARIMA grid completed with 56 scored configurations and four recorded timeouts.
- The matched Stage 4 comparison scored 120 forecasts per model. The scaled MAE was 0.229 for the selected ARIMAX and 0.271 for persistence. The saved LSTM and ARIMAX family scores use different evaluation windows.
- The Stage 5 replay is a broader persistence-only evaluation with 7,197 scored forecasts and a MAE of 3.279 °C. Its evaluation window and units differ from the matched Stage 4 comparison.

## Supporting evidence

- [Preprocessing report](stage_0_preprocessing/reports/data_preparation_report.md)
- [Preprocessing candidate review](stage_1_screening/reports/forecasting/candidate_selection_report.md)
- [Matched smoothing scores](stage_1_screening/tables/smoothing_and_one_step_mae.csv)
- [All 72 Stage 1 scores](stage_1_screening/tables/forecasting_summary/univariate_mlp_test_comparison.csv)
- [Horizon impact summary](stage_2_horizon_impact/comparison/metrics/horizon_impact_summary.csv)
- [Univariate comparison report](stage_3_advanced_models/model_comparison/stage3_univariate_model_comparison.md)
- [Univariate comparison scores](stage_3_advanced_models/model_comparison/stage3_univariate_best_metrics_by_family.csv)
- [ARIMA fit outcomes and timeouts](stage_3_advanced_models/univariate_arima/forecasting/arima_metrics.csv)
- [Saved multivariate scores](stage_4_multivariate_models/model_comparison/stage4_multivariate_best_metrics.csv)
- [Multivariate sensor-set summary](stage_4_multivariate_models/model_comparison/stage4_subset_comparison.csv)
- [Stage 5 report](stage_5_replay/report.md)
- [Stage 5 replay ledger](stage_5_replay/replay.csv)
- [Stage 5 forecast ledger](stage_5_replay/forecasts.csv)
- [Stage 5 manifest](stage_5_replay/manifest.json)
- [Matched Stage 4 forecast ledger](stage_4_multivariate_models/model_comparison/subset_c_arimax_vs_persistence.csv)
- [Matched Stage 4 scores](stage_4_multivariate_models/model_comparison/subset_c_arimax_vs_persistence_metrics.csv)
- [Run manifest](manifest.json)

The input hashes in the manifest record the Windows checkout used for the run. The two published source CSVs match those inputs after normalizing line endings. The commit IDs record the historical working snapshots used for the analysis.
