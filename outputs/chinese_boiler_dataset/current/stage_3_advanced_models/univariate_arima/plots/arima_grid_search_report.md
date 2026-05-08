# Stage 3 ARIMA Grid Search Review

## Scope
This report is generated from saved Stage 3 ARIMA artifacts. It does not rerun ARIMA.

## Evaluation Concepts
- `rolling_horizon` repeatedly refits ARIMA using only observations available before each forecast origin, then predicts the 3-minute target. This matches the operational forecasting question.
- `direct_test_path` was used as a diagnostic contrast. It fits ARIMA once on the training split and forecasts the full test period, which showed severe drift on raw data, so it is not part of the final ARIMA grid.
- `Persistence_rolling_horizon` is a separate baseline for rolling mode. It predicts that the future target equals the last available target value.
- Rolling windows are capped by granularity to keep repeated ARIMA refits feasible while preserving coverage across the test period.

## Fit Status

- `scored`: 45
- `failed`: 18

## Grid Planning

| Candidate | Local Minima Lag | Resolved Max p/q |
|---|---:|---:|
| raw_d1_smooth_none | 11 | 11 |
| 30s_d0_smooth_none | 5 | 5 |
| 1min_d1_smooth_none | 4 | 4 |

## Best ARIMA Per Candidate And Mode

| Candidate | Mode | Model | R2 | MAE | RMSE |
|---|---|---|---:|---:|---:|
| 1min_d1_smooth_none | rolling_horizon | ARIMA_p4_d0_q4 | 0.8463 | 0.2834 | 0.3509 |
| 30s_d0_smooth_none | rolling_horizon | ARIMA_p3_d0_q2 | 0.8087 | 0.3208 | 0.3834 |
| raw_d1_smooth_none | rolling_horizon | ARIMA_p1_d0_q2 | 0.7927 | 0.3205 | 0.4042 |

## Rolling ARIMA Versus Persistence

| Candidate | Model | R2 | MAE | RMSE |
|---|---|---:|---:|---:|
| 1min_d1_smooth_none | Best rolling ARIMA | 0.8463 | 0.2834 | 0.3509 |
| 1min_d1_smooth_none | Persistence | 0.8228 | 0.3016 | 0.3768 |
| 30s_d0_smooth_none | Best rolling ARIMA | 0.8087 | 0.3208 | 0.3834 |
| 30s_d0_smooth_none | Persistence | 0.7994 | 0.3216 | 0.3925 |
| raw_d1_smooth_none | Best rolling ARIMA | 0.7927 | 0.3205 | 0.4042 |
| raw_d1_smooth_none | Persistence | 0.7781 | 0.3284 | 0.4181 |

## Supporting Artifacts
- `grid_search/*_fit_status_heatmap.png`
- `grid_search/*_r2_heatmap.png` when scored fits exist
- `metrics/best_arima_metrics_by_candidate.png` when scored fits exist
- `forecast_windows/*_best_arima_forecast.png` when forecast CSVs exist
