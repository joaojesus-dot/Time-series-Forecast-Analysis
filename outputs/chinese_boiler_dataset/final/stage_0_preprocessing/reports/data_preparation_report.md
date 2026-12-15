# Data Preparation Report

## Stage 0 Decisions
- Target scaling: train-only `standard` scaling.
- Candidate granularities: raw, 30s, and 1min.
- Candidate transforms: level, first difference, and second difference.
- Candidate smoothing: none or train-only trailing rolling windows.
- Stage 1 receives the preprocessing candidate space and decides empirically which candidate works best.

## Preparation Sequence
- Missing-value repair.
- Train-fitted target scaling.
- Aggregation to the modeled granularities.
- First- and second-difference candidate generation.
- Train-only smoothing for MLP candidate selection.

## Missing-Value Repair
- Missing cells before repair: `30`.
- Cells repaired from `data_AutoReg.csv`: `30`.
- The repaired frame becomes the only source for later transformations and forecasts.

## Scaling
- Active scaling method: `standard`.
- Scaling methods compared before forecasting: `minmax, standard`.
- Scaling is fitted on train only so test remains unseen during preprocessing.
- A linear scaler is used so fitted forecasts can be converted back to the original target scale.

## Scaling Recommendation
- Recommended method for the next forecasting run: `standard`.
- Train-fitted min-max scaling reaches a test maximum of `1.236`, so future values move outside the nominal `[0, 1]` range.
- Standard scaling keeps the scaled level near unit variance (mean std across granularities `0.995`), which is a stable input scale for the MLP.
- Differenced signals are much less compressed with standard scaling (mean first-difference std `0.111` vs `0.018` for min-max), so the MLP has a stronger learning signal after differencing.
- Both methods are linear and preserve the same temporal shape and skewness; the choice is therefore about numerical conditioning, not changing the signal.

## Candidate Space Sent To Stage 1
- Base preprocessing candidates before MLP learning-rate expansion: `18`.
- Calculation: `3` granularities x `3` target transforms x `2` smoothing choices.
- Learning rate is a model hyperparameter, so it belongs to Stage 1 MLP screening rather than Stage 0 preprocessing.

## Multivariate Feature Sets Prepared For Later Stages
- Stages 1-3 are univariate and use target history only, so Candidate B/C exogenous variables are not part of those model inputs.
- Stage 4 uses the final target candidate `1min_d1_smooth_none` and compares Candidate B against Candidate C.
- Candidate C is the control-context extension: if it improves Stage 4 results, the evidence supports the predictive importance of desuperheating control-loop variables.

## Resampling Policy
| Key | Value |
|---|---|
| timestamp_column | date |
| input_frequency | 5s |
| label | right |
| closed | left |
| origin | start |
| drop_partial_windows | True |
| default_aggregation | mean |
| column_aggregations.TV_8329ZC.AV_0# | last |
| column_aggregations.YJJWSLL.AV_0# | mean |

## Smoothing Recommendation
- Smoothing is kept as a candidate preprocessing option, not as a mandatory transformation.
- Across the tested smoothing windows, the largest within-granularity target-standard-deviation change is about `0.123`.
- That small change means smoothing should be judged by Stage 1 forecasting metrics, not assumed to improve the signal.

## Differencing Diagnostics
| Granularity | Transform | Adf Pvalue | Kpss Pvalue | Stationary Recommended |
|---|---|---|---|---|
| raw | first_difference | 0.000 | 0.100 | True |
| raw | second_difference | 0.000 | 0.100 | True |
| 30s | first_difference | 0.000 | 0.100 | True |
| 30s | second_difference | 0.000 | 0.100 | True |
| 1min | first_difference | 0.000 | 0.100 | True |
| 1min | second_difference | 0.000 | 0.100 | True |

## Supporting Tables
- Full scaling, smoothing, stationarity, autocorrelation, and correlation diagnostics are stored under `tables/pre_forecasting_summary/`.
- The markdown report keeps only the evidence needed to defend the preprocessing choices.
