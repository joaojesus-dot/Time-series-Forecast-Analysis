# Candidate Selection Report

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Review dataset: chronological test block from the `20%` holdout split.
- Forecast horizon used for this review: `1step`.
- This is a chronological test-block candidate review, not random resampling or a separate model-selection split.
- `1step` means one row ahead at each granularity, so raw, 30s, and 1min scores are useful for within-granularity ranking but are not equal real-time forecast horizons.

## Screening Design
- Stage 0 produced `18` preprocessing candidates: 3 granularities x 3 target transforms x 2 smoothing choices.
- Stage 1 tested those candidates with 4 MLP learning rates, producing `72` training runs.
- Learning rate is reported as supporting evidence only; it is not part of the final dataset candidate identity.

## Final Candidate Per Granularity
| Granularity | Candidate Label | Role | Transform Name | Training Smoothing Window | Learning Rate Init | Mae | Rmse | R2 |
|---|---|---|---|---|---|---|---|---|
| raw | raw_d1_smooth_none | best_project_horizon_raw_candidate | first_difference | none | 0.0001 | 0.010 | 0.012 | 1.000 |
| 30s | 30s_d0_smooth_none | best_project_horizon_30s_candidate | level | none | 0.010 | 0.082 | 0.103 | 0.986 |
| 1min | 1min_d1_smooth_none | best_project_horizon_1min_candidate | first_difference | none | 0.010 | 0.141 | 0.177 | 0.960 |

## Selection Rationale
Reviewed top-three candidate list used for Stage 2 horizon-impact baselines. It contains one selected preprocessing candidate per granularity: raw d1 no smoothing, 30s d0 no smoothing as the simpler near-tie candidate, and 1min d1 no smoothing as the Stage 1 winner.

## Metric Evidence
- The selected combinations keep one preprocessing candidate per granularity so later stages can compare raw, 30s, and 1min behavior without mixing unequal one-step horizons into a single final decision.
- All selected candidates use `standard` scaling, matching the preprocessing recommendation.
- No selected candidate uses train-only smoothing because smoothing worsened the mean one-step metrics for every granularity.
- `30s_d0_smooth_none` is kept as the 30s candidate even though `30s_d1_smooth_none` has a slightly lower MAE, because the level candidate is a simpler near-tie with the same rounded R2 and avoids an extra transformation.
- Learning-rate evidence is used to control later MLP runtime, not to redefine the preprocessing candidates.

## Best Preprocessing Candidates Per Granularity
| Granularity | Candidate Label | Transform Name | Training Smoothing Window | Learning Rate Init | Mae | Rmse | R2 |
|---|---|---|---|---|---|---|---|
| 1min | 1min_d0_smooth_none | level | none | 0.005 | 0.141 | 0.176 | 0.960 |
| 1min | 1min_d1_smooth_none | first_difference | none | 0.010 | 0.141 | 0.177 | 0.960 |
| 1min | 1min_d2_smooth_none | second_difference | none | 0.0001 | 0.156 | 0.196 | 0.951 |
| 1min | 1min_d0_smooth_2min | level | 2min | 0.0001 | 0.157 | 0.204 | 0.946 |
| 1min | 1min_d1_smooth_2min | first_difference | 2min | 0.0001 | 0.169 | 0.214 | 0.941 |
| 30s | 30s_d0_smooth_none | level | none | 0.010 | 0.082 | 0.103 | 0.986 |
| 30s | 30s_d1_smooth_none | first_difference | none | 0.0001 | 0.082 | 0.103 | 0.986 |
| 30s | 30s_d2_smooth_none | second_difference | none | 0.0001 | 0.086 | 0.109 | 0.985 |
| 30s | 30s_d1_smooth_1min | first_difference | 1min | 0.0001 | 0.089 | 0.112 | 0.984 |
| 30s | 30s_d0_smooth_1min | level | 1min | 0.001 | 0.099 | 0.125 | 0.980 |
| raw | raw_d1_smooth_none | first_difference | none | 0.0001 | 0.010 | 0.012 | 1.000 |
| raw | raw_d2_smooth_none | second_difference | none | 0.0001 | 0.010 | 0.012 | 1.000 |
| raw | raw_d0_smooth_none | level | none | 0.001 | 0.012 | 0.015 | 1.000 |
| raw | raw_d1_smooth_30s | first_difference | 30s | 0.0001 | 0.015 | 0.019 | 1.000 |
| raw | raw_d0_smooth_30s | level | 30s | 0.001 | 0.016 | 0.020 | 0.999 |

## Best MLP Runs Per Granularity
| Granularity | Candidate Label | Transform Name | Training Smoothing Window | Learning Rate Init | Mae | Rmse | R2 |
|---|---|---|---|---|---|---|---|
| 1min | 1min_d0_smooth_none | level | none | 0.005 | 0.141 | 0.176 | 0.960 |
| 1min | 1min_d1_smooth_none | first_difference | none | 0.010 | 0.141 | 0.177 | 0.960 |
| 1min | 1min_d1_smooth_none | first_difference | none | 0.001 | 0.141 | 0.177 | 0.960 |
| 30s | 30s_d0_smooth_none | level | none | 0.010 | 0.082 | 0.103 | 0.986 |
| 30s | 30s_d1_smooth_none | first_difference | none | 0.0001 | 0.082 | 0.103 | 0.986 |
| 30s | 30s_d1_smooth_none | first_difference | none | 0.001 | 0.082 | 0.103 | 0.986 |
| raw | raw_d1_smooth_none | first_difference | none | 0.0001 | 0.010 | 0.012 | 1.000 |
| raw | raw_d1_smooth_none | first_difference | none | 0.001 | 0.010 | 0.012 | 1.000 |
| raw | raw_d1_smooth_none | first_difference | none | 0.005 | 0.010 | 0.012 | 1.000 |

## Smoothing Evidence
| Granularity | Training Smoothing Window | Mean Mae | Mean Rmse | Mean R2 |
|---|---|---|---|---|
| 1min | 2min | 0.177 | 0.224 | 0.935 |
| 1min | none | 0.147 | 0.185 | 0.956 |
| 30s | 1min | 0.114 | 0.145 | 0.973 |
| 30s | none | 0.085 | 0.107 | 0.985 |
| raw | 30s | 0.019 | 0.024 | 0.999 |
| raw | none | 0.012 | 0.015 | 1.000 |

## Transform Evidence
| Granularity | Transform Name | Mean Mae | Mean Rmse | Mean R2 |
|---|---|---|---|---|
| 1min | first_difference | 0.156 | 0.197 | 0.949 |
| 1min | level | 0.152 | 0.193 | 0.952 |
| 1min | second_difference | 0.177 | 0.224 | 0.934 |
| 30s | first_difference | 0.097 | 0.122 | 0.980 |
| 30s | level | 0.096 | 0.122 | 0.981 |
| 30s | second_difference | 0.106 | 0.134 | 0.976 |
| raw | first_difference | 0.014 | 0.017 | 1.000 |
| raw | level | 0.017 | 0.022 | 0.999 |
| raw | second_difference | 0.015 | 0.019 | 0.999 |

## Learning-Rate Evidence
| Learning Rate Init | Mean Mae | Mean Rmse | Mean R2 |
|---|---|---|---|
| 0.0001 | 0.091 | 0.115 | 0.975 |
| 0.001 | 0.092 | 0.116 | 0.975 |
| 0.005 | 0.094 | 0.118 | 0.974 |
| 0.010 | 0.093 | 0.117 | 0.974 |

## Next Stage
- Use the selected combinations as the reduced candidate set for Stage 2 horizon-impact testing.
- Stage 1 remains a `1step` screening task; the project-objective horizon is `3min`. At that horizon, forecast steps are: raw=36, 30s=6, 1min=3.
- One-step results justify preprocessing and candidate reduction; they should not be presented as the final `3min` forecasting result.
