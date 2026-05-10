# Univariate ARIMA

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.
- Stage 3 is the advanced univariate model review at the project 3-minute horizon.
- `1min_d1_smooth_none` is the primary candidate after Stage 2 because it had the strongest 3-minute baseline evidence.
- Raw and 30s runs remain supporting exploratory evidence; they do not override the Stage 2 narrowing decision.
- Narrative tables use R2, RMSE, MAE, and bias. Percentage errors are kept out of the report because the target is scaled/differenced.

## Best Scored Result Per Candidate
| Granularity | Candidate Label | Evaluation Mode | Model | P | D | Q | Mae | Rmse | Bias | R2 | Rolling Windows | Fit Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | rolling_horizon | ARIMA_p4_d0_q4 | 4 | 0 | 4 | 0.283 | 0.351 | 0.008 | 0.846 | 120 | 224.064 |
| 30s | 30s_d0_smooth_none | rolling_horizon | ARIMA_p3_d0_q2 | 3 | 0 | 2 | 0.321 | 0.383 | -0.060 | 0.809 | 240 | 471.249 |
| raw | raw_d1_smooth_none | rolling_horizon | ARIMA_p1_d0_q2 | 1 | 0 | 2 | 0.321 | 0.404 | 0.005 | 0.793 | 480 | 1585.724 |

## Evaluation Concepts
- `rolling_horizon` repeatedly refits ARIMA using only observations available before each forecast origin, then predicts the configured 3-minute horizon. This matches the operational question: given data available now, what is the temperature 3 minutes from now?
- `direct_test_path` was used only as a diagnostic contrast. It fits ARIMA once on the train split and forecasts the whole test period, which measured long-path simulation stability and showed severe drift on raw data, so it is not part of the final ARIMA grid.
- `Persistence_rolling_horizon` is a separate baseline for rolling mode. It predicts that the future value will be equal to the last available value. ARIMA must beat this baseline to show value beyond simple process inertia.
- Rolling windows are capped by granularity to keep repeated ARIMA refits feasible while covering the test period with evenly spaced forecast origins.
- The p/q grid uses `[1, 2, 3]` plus the local-minima lag signal per granularity; p and q are crossed independently. d is constrained so preprocessing differencing plus ARIMA differencing does not exceed the configured maximum effective differencing order.
- Rolling window caps: `raw`=480, `30s`=240, `1min`=120.

## Run Findings
### Final Candidate Result

| Candidate Label | Evaluation Mode | Model | P | D | Q | Mae | Rmse | Bias | R2 | Rolling Windows | Fit Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | rolling_horizon | ARIMA_p4_d0_q4 | 4 | 0 | 4 | 0.283 | 0.351 | 0.008 | 0.846 | 120 | 224.064 |

### Best ARIMA Order Per Candidate And Mode

| Candidate Label | Evaluation Mode | Model | P | D | Q | Mae | Rmse | Bias | R2 | Rolling Windows | Fit Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | rolling_horizon | ARIMA_p4_d0_q4 | 4 | 0 | 4 | 0.283 | 0.351 | 0.008 | 0.846 | 120 | 224.064 |
| 30s_d0_smooth_none | rolling_horizon | ARIMA_p3_d0_q2 | 3 | 0 | 2 | 0.321 | 0.383 | -0.060 | 0.809 | 240 | 471.249 |
| raw_d1_smooth_none | rolling_horizon | ARIMA_p1_d0_q2 | 1 | 0 | 2 | 0.321 | 0.404 | 0.005 | 0.793 | 480 | 1585.724 |

### Interpretation

- ARIMA is the strongest Stage 3 univariate family when judged on the final `1min_d1_smooth_none` path.
- Raw and 30s ARIMA rows remain useful as exploratory evidence, but the Stage 2 narrowing decision means they do not drive the Stage 4 dataset choice.

### Rolling ARIMA Versus Persistence

| Candidate Label | Comparison Model | Model | Mae | Rmse | R2 | Rolling Windows | Fit Seconds |
|---|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | Best rolling ARIMA | ARIMA_p4_d0_q4 | 0.283 | 0.351 | 0.846 | 120 | 224.064 |
| 1min_d1_smooth_none | Persistence | Persistence_rolling_horizon | 0.302 | 0.377 | 0.823 | 120 | 0.000 |
| 30s_d0_smooth_none | Best rolling ARIMA | ARIMA_p3_d0_q2 | 0.321 | 0.383 | 0.809 | 240 | 471.249 |
| 30s_d0_smooth_none | Persistence | Persistence_rolling_horizon | 0.322 | 0.393 | 0.799 | 240 | 0.000 |
| raw_d1_smooth_none | Best rolling ARIMA | ARIMA_p1_d0_q2 | 0.321 | 0.404 | 0.793 | 480 | 1585.724 |
| raw_d1_smooth_none | Persistence | Persistence_rolling_horizon | 0.328 | 0.418 | 0.778 | 480 | 0.000 |