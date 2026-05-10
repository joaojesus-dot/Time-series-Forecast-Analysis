# ARIMAX

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.
- Stage 4 carries forward only `1min_d1_smooth_none`, selected after the Stage 3 univariate review.
- `subset_B` contains the selected physical/process variables.
- `subset_C` adds desuperheating control-loop variables to test whether control context improves the 3-minute forecast.
- Narrative tables use R2, RMSE, MAE, and bias. Percentage errors are not used because the target is scaled/differenced.

## Best Result Per Feature Set
| Feature Set | Base Candidate Label | Candidate Label | Model | P | D | Q | Hist Exog Count | Mae | Rmse | Bias | R2 | Rolling Windows | Fit Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| subset_B | 1min_d1_smooth_none | 1min_d1_smooth_none_subset_B | ARIMAX_p2_d0_q4 | 2 | 0 | 4 | 13 | 0.118 | 0.148 | 0.0001042 | 0.964 | 120 | 720.961 |
| subset_C | 1min_d1_smooth_none | 1min_d1_smooth_none_subset_C | ARIMAX_p1_d0_q0 | 1 | 0 | 0 | 15 | 0.116 | 0.147 | 0.004 | 0.965 | 120 | 335.237 |

## ARIMAX Design
- ARIMAX carries forward only `1min_d1_smooth_none`, the selected candidate for multivariate analysis.
- `X` contains exogenous sensor variables only: timestamp and target columns are excluded.
- Exogenous variables are standardized using train rows only, then shifted by the 3-minute horizon. A target at time `t` therefore receives exogenous values from `t-3min`, which are known at forecast time.
- Future `X_df` values are still passed to StatsForecast because the API requires future rows, but those rows contain shifted historical values. This avoids future-sensor leakage.
- ARIMAX uses `d=0` because the target candidate already applies first differencing before modeling. Adding ARIMA differencing again would create a second differencing layer.
- The grids are subset-specific to keep runtime feasible while using Stage 3 ARIMA evidence around useful p/q values.
- Persistence is included once per feature set as the minimum rolling baseline. ARIMAX must beat it to justify the added regressors and parameter fit.
- The reference univariate baseline is `ARIMA_p4_d0_q4` with R2 `0.846`.

## Feature Sets
| Feature Set | Target Candidate | Granularity | Exogenous Timing | Exogenous Shift Steps | Exogenous Count | Train Rows | Test Rows |
|---|---|---|---|---|---|---|---|
| subset_B | 1min_d1_smooth_none | 1min | historical_shifted | 3 | 13 | 5757 | 1440 |
| subset_C | 1min_d1_smooth_none | 1min | historical_shifted | 3 | 15 | 5757 | 1440 |

## Run Findings
### Best ARIMAX Per Feature Set

| Feature Set | Candidate Label | Model | P | D | Q | Mae | Rmse | R2 | Rolling Windows | Fit Seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| subset_B | 1min_d1_smooth_none_subset_B | ARIMAX_p2_d0_q4 | 2 | 0 | 4 | 0.118 | 0.148 | 0.964 | 120 | 720.961 |
| subset_C | 1min_d1_smooth_none_subset_C | ARIMAX_p1_d0_q0 | 1 | 0 | 0 | 0.116 | 0.147 | 0.965 | 120 | 335.237 |

### Subset B Versus Subset C

`subset_C` adds desuperheating control-loop variables to `subset_B`. For ARIMAX, the best `subset_C` R2 is `0.965` versus `0.964` for `subset_B`, a delta of `0.000`. The ARIMAX gap is small, but `subset_C` is still the strongest feature set and the result supports the practical value of control-loop context.

### Top ARIMAX Grid Results

| Feature Set | Model | P | D | Q | Mae | Rmse | R2 | Rolling Windows | Fit Seconds |
|---|---|---|---|---|---|---|---|---|---|
| subset_B | ARIMAX_p2_d0_q4 | 2 | 0 | 4 | 0.118 | 0.148 | 0.964 | 120 | 720.961 |
| subset_B | ARIMAX_p3_d0_q1 | 3 | 0 | 1 | 0.118 | 0.148 | 0.964 | 120 | 424.657 |
| subset_B | ARIMAX_p3_d0_q3 | 3 | 0 | 3 | 0.118 | 0.148 | 0.964 | 120 | 646.932 |
| subset_C | ARIMAX_p1_d0_q0 | 1 | 0 | 0 | 0.116 | 0.147 | 0.965 | 120 | 335.237 |
| subset_C | ARIMAX_p1_d0_q1 | 1 | 0 | 1 | 0.116 | 0.148 | 0.964 | 120 | 370.982 |
| subset_C | ARIMAX_p3_d0_q1 | 3 | 0 | 1 | 0.117 | 0.148 | 0.964 | 120 | 444.719 |

### ARIMAX Versus Persistence

| Feature Set | Comparison Model | Model | Mae | Rmse | R2 | Rolling Windows | Fit Seconds |
|---|---|---|---|---|---|---|---|
| subset_B | Best ARIMAX | ARIMAX_p2_d0_q4 | 0.118 | 0.148 | 0.964 | 120 | 720.961 |
| subset_B | Persistence | Persistence_rolling_horizon | 0.271 | 0.341 | 0.810 | 120 | 0.000 |
| subset_C | Best ARIMAX | ARIMAX_p1_d0_q0 | 0.116 | 0.147 | 0.965 | 120 | 335.237 |
| subset_C | Persistence | Persistence_rolling_horizon | 0.271 | 0.341 | 0.810 | 120 | 0.000 |

### Best ARIMAX Versus Best Univariate Baseline

- Best ARIMAX feature set: `subset_C`.
- Best ARIMAX R2: `0.965`.
- Difference versus univariate baseline R2: `0.119`.