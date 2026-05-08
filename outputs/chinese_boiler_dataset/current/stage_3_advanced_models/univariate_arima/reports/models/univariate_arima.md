# Univariate ARIMA

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.

## Active Configuration
| Key | Value |
|---|---|
| enabled | True |
| order | [1, 0, 1] |
| d_grid | [0, 1] |
| season_length | 1 |
| seasonal_order | [0, 0, 0] |
| method | CSS-ML |
| candidate_selection | candidate_per_granularity |
| selected_candidate_combinations | [{"granularity": "raw", "difference_order": 1, "transform_name": "first_difference", "training_smoothing_window": "none", "role": "best_project_horizon_raw_candidate"}, {"granularity": "30s", "difference_order": 0, "transform_name": "level", "training_smoothing_window": "none", "role": "best_project_horizon_30s_candidate"}, {"granularity": "1min", "difference_order": 1, "transform_name": "first_difference", "training_smoothing_window": "none", "role": "best_project_horizon_1min_candidate"}] |
| use_selected_candidate_combinations | True |
| resume_existing_outputs | True |
| evaluation_modes | ["rolling_horizon"] |
| p_values | [1, 2, 3] |
| q_values | [1, 2, 3] |
| allow_mixed_p_q | True |
| include_local_minima_in_p_q_grid | True |
| include_local_minima_lag | False |
| use_local_minima_as_max_p_q | True |
| local_minima_lag_statistic | median |
| min_p_q | 1 |
| max_effective_difference_order | 2 |
| rolling_max_windows_by_granularity.raw | 480 |
| rolling_max_windows_by_granularity.30s | 240 |
| rolling_max_windows_by_granularity.1min | 120 |
| include_persistence_baseline | True |
| timeout_seconds_per_fit | 300 |
| timeout_seconds_by_granularity.raw | 2100 |
| timeout_seconds_by_granularity.30s | 600 |
| timeout_seconds_by_granularity.1min | 300 |

## Metrics
| Granularity | Candidate Label | Evaluation Mode | Model | P | D | Q | Mae | Rmse | Mape | Smape | Bias | R2 | Rolling Windows | Rolling Horizon Steps | Forecast Output Scale |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | rolling_horizon | Persistence_rolling_horizon | 0 | 0 | 0 | 0.302 | 0.377 | 97.853 | 63.560 | 0.003 | 0.823 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p1_d0_q1 | 1 | 0 | 1 | 0.299 | 0.375 | 97.469 | 63.914 | 0.010 | 0.824 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p1_d0_q2 | 1 | 0 | 2 | 0.298 | 0.375 | 97.433 | 64.018 | 0.010 | 0.824 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p1_d0_q3 | 1 | 0 | 3 | 0.297 | 0.374 | 97.382 | 64.059 | 0.010 | 0.825 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p2_d0_q1 | 2 | 0 | 1 | 0.298 | 0.375 | 97.432 | 64.246 | 0.010 | 0.825 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p2_d0_q2 | 2 | 0 | 2 | 0.298 | 0.375 | 97.480 | 64.126 | 0.010 | 0.825 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p2_d0_q3 | 2 | 0 | 3 | 0.286 | 0.355 | 94.488 | 61.017 | 0.011 | 0.843 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p3_d0_q1 | 3 | 0 | 1 | 0.297 | 0.375 | 97.464 | 64.009 | 0.009 | 0.825 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p3_d0_q2 | 3 | 0 | 2 | 0.297 | 0.374 | 97.210 | 63.858 | 0.009 | 0.825 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p3_d0_q3 | 3 | 0 | 3 | 0.284 | 0.353 | 93.375 | 59.514 | 0.010 | 0.845 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p4_d0_q4 | 4 | 0 | 4 | 0.283 | 0.351 | 93.676 | 59.728 | 0.008 | 0.846 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p1_d1_q1 | 1 | 1 | 1 | 0.298 | 0.376 | 96.635 | 63.702 | 0.013 | 0.824 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p1_d1_q2 | 1 | 1 | 2 | 0.299 | 0.376 | 97.397 | 63.799 | 0.011 | 0.824 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p1_d1_q3 | 1 | 1 | 3 | 0.299 | 0.376 | 98.044 | 64.062 | 0.010 | 0.823 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p2_d1_q1 | 2 | 1 | 1 | 0.299 | 0.376 | 95.802 | 63.665 | 0.014 | 0.823 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p2_d1_q2 | 2 | 1 | 2 | 0.298 | 0.375 | 96.645 | 63.469 | 0.013 | 0.824 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p2_d1_q3 | 2 | 1 | 3 | 0.299 | 0.376 | 97.677 | 64.069 | 0.010 | 0.824 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p3_d1_q1 | 3 | 1 | 1 | 0.298 | 0.376 | 97.723 | 64.205 | 0.009 | 0.824 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p3_d1_q2 | 3 | 1 | 2 | 0.297 | 0.375 | 97.491 | 64.186 | 0.011 | 0.825 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p3_d1_q3 | 3 | 1 | 3 | 0.297 | 0.375 | 97.291 | 63.861 | 0.010 | 0.825 | 120 | 3 | scaled |
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p4_d1_q4 | 4 | 1 | 4 |  |  |  |  |  |  | 0 | 0 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | Persistence_rolling_horizon | 0 | 0 | 0 | 0.322 | 0.393 | 247.733 | 69.213 | -0.023 | 0.799 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p1_d0_q1 | 1 | 0 | 1 | 0.318 | 0.384 | 241.513 | 69.762 | -0.050 | 0.808 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p1_d0_q2 | 1 | 0 | 2 | 0.319 | 0.384 | 239.722 | 69.399 | -0.055 | 0.808 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p1_d0_q3 | 1 | 0 | 3 | 0.320 | 0.385 | 240.186 | 69.266 | -0.056 | 0.807 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p2_d0_q1 | 2 | 0 | 1 | 0.320 | 0.385 | 239.974 | 69.226 | -0.056 | 0.808 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p2_d0_q2 | 2 | 0 | 2 | 0.322 | 0.385 | 246.204 | 69.942 | -0.063 | 0.807 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p2_d0_q3 | 2 | 0 | 3 | 0.322 | 0.385 | 245.348 | 69.786 | -0.063 | 0.807 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p3_d0_q1 | 3 | 0 | 1 | 0.320 | 0.385 | 240.717 | 69.439 | -0.057 | 0.807 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p3_d0_q2 | 3 | 0 | 2 | 0.321 | 0.383 | 246.755 | 69.738 | -0.060 | 0.809 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p3_d0_q3 | 3 | 0 | 3 | 0.322 | 0.385 | 245.490 | 69.781 | -0.063 | 0.807 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p5_d0_q5 | 5 | 0 | 5 |  |  |  |  |  |  | 0 | 0 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p1_d1_q1 | 1 | 1 | 1 | 0.321 | 0.392 | 257.459 | 68.293 | -0.024 | 0.800 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p1_d1_q2 | 1 | 1 | 2 | 0.321 | 0.392 | 258.261 | 68.284 | -0.024 | 0.800 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p1_d1_q3 | 1 | 1 | 3 | 0.321 | 0.392 | 261.134 | 68.308 | -0.025 | 0.800 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p2_d1_q1 | 2 | 1 | 1 | 0.321 | 0.392 | 257.875 | 68.229 | -0.024 | 0.800 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p2_d1_q2 | 2 | 1 | 2 | 0.321 | 0.392 | 261.170 | 68.356 | -0.025 | 0.800 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p2_d1_q3 | 2 | 1 | 3 |  |  |  |  |  |  | 0 | 0 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p3_d1_q1 | 3 | 1 | 1 | 0.321 | 0.392 | 258.284 | 68.288 | -0.024 | 0.800 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p3_d1_q2 | 3 | 1 | 2 | 0.321 | 0.392 | 261.797 | 68.166 | -0.025 | 0.800 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p3_d1_q3 | 3 | 1 | 3 | 0.322 | 0.393 | 247.818 | 69.210 | -0.023 | 0.799 | 240 | 6 | scaled |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p5_d1_q5 | 5 | 1 | 5 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | Persistence_rolling_horizon | 0 | 0 | 0 | 0.328 | 0.418 | 175.111 | 66.015 | 0.003 | 0.778 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p1_d0_q1 | 1 | 0 | 1 | 0.323 | 0.406 | 186.482 | 65.682 | 0.006 | 0.791 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p1_d0_q2 | 1 | 0 | 2 | 0.321 | 0.404 | 188.861 | 65.507 | 0.005 | 0.793 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p1_d0_q3 | 1 | 0 | 3 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p2_d0_q1 | 2 | 0 | 1 | 0.320 | 0.405 | 189.763 | 65.496 | 0.004 | 0.792 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p2_d0_q2 | 2 | 0 | 2 | 0.320 | 0.404 | 189.274 | 65.462 | 0.004 | 0.793 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p2_d0_q3 | 2 | 0 | 3 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p3_d0_q1 | 3 | 0 | 1 | 0.320 | 0.405 | 189.650 | 65.465 | 0.004 | 0.792 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p3_d0_q2 | 3 | 0 | 2 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p3_d0_q3 | 3 | 0 | 3 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p11_d0_q11 | 11 | 0 | 11 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p1_d1_q1 | 1 | 1 | 1 | 0.740 | 0.911 | 602.124 | 101.283 | 0.022 | -0.054 | 480 | 36 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p1_d1_q2 | 1 | 1 | 2 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p1_d1_q3 | 1 | 1 | 3 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p2_d1_q1 | 2 | 1 | 1 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p2_d1_q2 | 2 | 1 | 2 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p2_d1_q3 | 2 | 1 | 3 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p3_d1_q1 | 3 | 1 | 1 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p3_d1_q2 | 3 | 1 | 2 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p3_d1_q3 | 3 | 1 | 3 |  |  |  |  |  |  | 0 | 0 | scaled |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p11_d1_q11 | 11 | 1 | 11 |  |  |  |  |  |  | 0 | 0 | scaled |

## Evaluation Concepts
- `rolling_horizon` repeatedly refits ARIMA using only observations available before each forecast origin, then predicts the configured 3-minute horizon. This matches the operational question: given data available now, what is the temperature 3 minutes from now?
- `direct_test_path` was used only as a diagnostic contrast. It fits ARIMA once on the train split and forecasts the whole test period, which measured long-path simulation stability and showed severe drift on raw data, so it is not part of the final ARIMA grid.
- `Persistence_rolling_horizon` is a separate baseline for rolling mode. It predicts that the future value will be equal to the last available value. ARIMA must beat this baseline to show value beyond simple process inertia.
- Rolling windows are capped by granularity to keep repeated ARIMA refits feasible while covering the test period with evenly spaced forecast origins.
- The p/q grid uses `[1, 2, 3]` plus the local-minima lag signal per granularity; p and q are crossed independently. d is constrained so preprocessing differencing plus ARIMA differencing does not exceed the configured maximum effective differencing order.
- Rolling window caps: `raw`=480, `30s`=240, `1min`=120.

## Run Findings
### Best ARIMA Order Per Candidate And Mode

| Candidate Label | Evaluation Mode | Model | P | D | Q | Mae | Rmse | R2 | Rolling Windows |
|---|---|---|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | rolling_horizon | ARIMA_p4_d0_q4 | 4 | 0 | 4 | 0.283 | 0.351 | 0.846 | 120 |
| 30s_d0_smooth_none | rolling_horizon | ARIMA_p3_d0_q2 | 3 | 0 | 2 | 0.321 | 0.383 | 0.809 | 240 |
| raw_d1_smooth_none | rolling_horizon | ARIMA_p1_d0_q2 | 1 | 0 | 2 | 0.321 | 0.404 | 0.793 | 480 |

### Rolling ARIMA Versus Persistence

| Candidate Label | Comparison Model | Model | Mae | Rmse | R2 | Rolling Windows |
|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | Best rolling ARIMA | ARIMA_p4_d0_q4 | 0.283 | 0.351 | 0.846 | 120 |
| 1min_d1_smooth_none | Persistence | Persistence_rolling_horizon | 0.302 | 0.377 | 0.823 | 120 |
| 30s_d0_smooth_none | Best rolling ARIMA | ARIMA_p3_d0_q2 | 0.321 | 0.383 | 0.809 | 240 |
| 30s_d0_smooth_none | Persistence | Persistence_rolling_horizon | 0.322 | 0.393 | 0.799 | 240 |
| raw_d1_smooth_none | Best rolling ARIMA | ARIMA_p1_d0_q2 | 0.321 | 0.404 | 0.793 | 480 |
| raw_d1_smooth_none | Persistence | Persistence_rolling_horizon | 0.328 | 0.418 | 0.778 | 480 |