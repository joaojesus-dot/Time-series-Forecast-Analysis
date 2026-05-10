# Univariate Exponential Smoothing

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.
- Stage 3 is the advanced univariate model review at the project 3-minute horizon.
- `1min_d1_smooth_none` is the primary candidate after Stage 2 because it had the strongest 3-minute baseline evidence.
- Raw and 30s runs remain supporting exploratory evidence; they do not override the Stage 2 narrowing decision.
- Narrative tables use R2, RMSE, MAE, and bias. Percentage errors are kept out of the report because the target is scaled/differenced.

## Best Scored Result Per Candidate
| Granularity | Candidate Label | Evaluation Mode | Model | Smoothing Model Family | Alpha | Beta | Mae | Rmse | Bias | R2 | Rolling Windows | Fit Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | rolling_horizon | auto_ets_nonseasonal_reference | AutoETS | 0.023 | 0.0001 | 0.313 | 0.392 | -0.001 | 0.808 | 120 | 162.584 |
| 30s | 30s_d0_smooth_none | rolling_horizon | ses_optimized_reference | SES | 0.990 |  | 0.322 | 0.393 | -0.023 | 0.799 | 240 | 87.872 |
| raw | raw_d1_smooth_none | rolling_horizon | ses_alpha_0p1 | SES | 0.100 |  | 0.497 | 0.613 | 0.007 | 0.522 | 480 | 112.894 |

## Evaluation Concepts
- Stage 3 exponential smoothing uses `rolling_horizon`: each forecast is made from data available at that forecast origin, then evaluated against the 3-minute target.
- `alpha` controls level adaptation. Higher alpha gives more weight to the newest observation.
- `beta` controls trend adaptation in Holt's method. The manual grid keeps `beta <= alpha` to avoid unstable trend updates.
- Manual SES/Holt grids provide defendable parameter evidence; StatsForecast optimized SES, Holt, and AutoETS are included as reference checks.
- `Persistence_rolling_horizon` is the minimum baseline and predicts the future target as the last available target value.
- Rolling window caps: `raw`=480, `30s`=240, `1min`=120.

## Run Findings
### Final Candidate Result

| Candidate Label | Smoothing Model Family | Model | Parameter Source | Alpha | Beta | Mae | Rmse | Bias | R2 | Rolling Windows | Fit Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | AutoETS | auto_ets_nonseasonal_reference | statsforecast_optimized_reference | 0.023 | 0.0001 | 0.313 | 0.392 | -0.001 | 0.808 | 120 | 162.584 |

### Best Exponential Smoothing Model Per Candidate

| Candidate Label | Smoothing Model Family | Model | Parameter Source | Alpha | Beta | Mae | Rmse | Bias | R2 | Rolling Windows | Fit Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | AutoETS | auto_ets_nonseasonal_reference | statsforecast_optimized_reference | 0.023 | 0.0001 | 0.313 | 0.392 | -0.001 | 0.808 | 120 | 162.584 |
| 30s_d0_smooth_none | SES | ses_optimized_reference | statsforecast_optimized_reference | 0.990 |  | 0.322 | 0.393 | -0.023 | 0.799 | 240 | 87.872 |
| raw_d1_smooth_none | SES | ses_alpha_0p1 | manual_grid | 0.100 |  | 0.497 | 0.613 | 0.007 | 0.522 | 480 | 112.894 |

### Interpretation

- ETS is retained as a simple smoothing reference, but it does not beat the best Stage 3 univariate ARIMA on the final 1-minute candidate.
- Because persistence is a strong baseline for this temperature signal, ETS must beat persistence clearly to justify carrying it forward.

### Top 3 Parameter Combinations Per Candidate

| Candidate Label | Smoothing Model Family | Model | Alpha | Beta | Mae | Rmse | R2 | Fit Seconds |
|---|---|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | AutoETS | auto_ets_nonseasonal_reference | 0.023 | 0.0001 | 0.313 | 0.392 | 0.808 | 162.584 |
| 1min_d1_smooth_none | Holt | holt_optimized_reference | 0.023 | 0.0001015 | 0.313 | 0.392 | 0.808 | 147.200 |
| 1min_d1_smooth_none | SES | ses_optimized_reference | 0.061 |  | 0.328 | 0.416 | 0.784 | 30.953 |
| 30s_d0_smooth_none | SES | ses_optimized_reference | 0.990 |  | 0.322 | 0.393 | 0.799 | 87.872 |
| 30s_d0_smooth_none | SES | ses_alpha_0p9 | 0.900 |  | 0.323 | 0.394 | 0.797 | 10.055 |
| 30s_d0_smooth_none | SES | ses_alpha_0p8 | 0.800 |  | 0.324 | 0.397 | 0.795 | 9.965 |
| raw_d1_smooth_none | SES | ses_alpha_0p1 | 0.100 |  | 0.497 | 0.613 | 0.522 | 112.894 |
| raw_d1_smooth_none | SES | ses_alpha_0p2 | 0.200 |  | 0.559 | 0.692 | 0.393 | 112.838 |
| raw_d1_smooth_none | SES | ses_alpha_0p3 | 0.300 |  | 0.596 | 0.739 | 0.308 | 113.058 |

### Exponential Smoothing Versus Persistence

| Candidate Label | Comparison Model | Model | Mae | Rmse | R2 | Fit Seconds |
|---|---|---|---|---|---|---|
| 1min_d1_smooth_none | Best exponential smoothing | auto_ets_nonseasonal_reference | 0.313 | 0.392 | 0.808 | 162.584 |
| 1min_d1_smooth_none | Persistence | Persistence_rolling_horizon | 0.302 | 0.377 | 0.823 | 0.000 |
| 30s_d0_smooth_none | Best exponential smoothing | ses_optimized_reference | 0.322 | 0.393 | 0.799 | 87.872 |
| 30s_d0_smooth_none | Persistence | Persistence_rolling_horizon | 0.322 | 0.393 | 0.799 | 0.000 |
| raw_d1_smooth_none | Best exponential smoothing | ses_alpha_0p1 | 0.497 | 0.613 | 0.522 | 112.894 |
| raw_d1_smooth_none | Persistence | Persistence_rolling_horizon | 0.328 | 0.418 | 0.778 | 0.000 |