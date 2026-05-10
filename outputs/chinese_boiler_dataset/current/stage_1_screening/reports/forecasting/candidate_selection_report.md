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
| raw | raw_d1_smooth_none | best_project_horizon_raw_candidate | first_difference | none | 0.0001 | 0.104 | 0.132 | 1.000 |
| 30s | 30s_d0_smooth_none | best_project_horizon_30s_candidate | level | none | 0.005 | 0.884 | 1.120 | 0.986 |
| 1min | 1min_d1_smooth_none | best_project_horizon_1min_candidate | first_difference | none | 0.010 | 1.510 | 1.896 | 0.960 |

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
| 1min | 1min_d1_smooth_none | first_difference | none | 0.010 | 1.510 | 1.896 | 0.960 |
| 1min | 1min_d0_smooth_none | level | none | 0.010 | 1.516 | 1.907 | 0.959 |
| 1min | 1min_d0_smooth_2min | level | 2min | 0.0001 | 1.573 | 1.973 | 0.957 |
| 1min | 1min_d2_smooth_none | second_difference | none | 0.0001 | 1.613 | 2.029 | 0.954 |
| 1min | 1min_d1_smooth_2min | first_difference | 2min | 0.0001 | 2.635 | 3.282 | 0.880 |
| 30s | 30s_d1_smooth_none | first_difference | none | 0.0001 | 0.879 | 1.109 | 0.986 |
| 30s | 30s_d0_smooth_none | level | none | 0.005 | 0.884 | 1.120 | 0.986 |
| 30s | 30s_d2_smooth_none | second_difference | none | 0.0001 | 0.913 | 1.159 | 0.985 |
| 30s | 30s_d0_smooth_1min | level | 1min | 0.0001 | 0.917 | 1.156 | 0.985 |
| 30s | 30s_d1_smooth_1min | first_difference | 1min | 0.0001 | 1.532 | 1.936 | 0.958 |
| raw | raw_d1_smooth_none | first_difference | none | 0.0001 | 0.104 | 0.132 | 1.000 |
| raw | raw_d2_smooth_none | second_difference | none | 0.0001 | 0.106 | 0.133 | 1.000 |
| raw | raw_d0_smooth_none | level | none | 0.005 | 0.170 | 0.214 | 0.999 |
| raw | raw_d1_smooth_30s | first_difference | 30s | 0.0001 | 0.191 | 0.238 | 0.999 |
| raw | raw_d0_smooth_30s | level | 30s | 0.0001 | 0.218 | 0.274 | 0.999 |

## Best MLP Runs Per Granularity
| Granularity | Candidate Label | Transform Name | Training Smoothing Window | Learning Rate Init | Mae | Rmse | R2 |
|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | first_difference | none | 0.010 | 1.510 | 1.896 | 0.960 |
| 1min | 1min_d1_smooth_none | first_difference | none | 0.0001 | 1.512 | 1.898 | 0.960 |
| 1min | 1min_d1_smooth_none | first_difference | none | 0.001 | 1.515 | 1.898 | 0.960 |
| 30s | 30s_d1_smooth_none | first_difference | none | 0.0001 | 0.879 | 1.109 | 0.986 |
| 30s | 30s_d0_smooth_none | level | none | 0.005 | 0.884 | 1.120 | 0.986 |
| 30s | 30s_d0_smooth_none | level | none | 0.010 | 0.884 | 1.111 | 0.986 |
| raw | raw_d1_smooth_none | first_difference | none | 0.0001 | 0.104 | 0.132 | 1.000 |
| raw | raw_d2_smooth_none | second_difference | none | 0.0001 | 0.106 | 0.133 | 1.000 |
| raw | raw_d1_smooth_none | first_difference | none | 0.001 | 0.110 | 0.138 | 1.000 |

## Smoothing Evidence
| Granularity | Training Smoothing Window | Mean Mae | Mean Rmse | Mean R2 |
|---|---|---|---|---|
| 1min | 2min | 2.620 | 3.293 | 0.876 |
| 1min | none | 1.554 | 1.953 | 0.957 |
| 30s | 1min | 1.722 | 2.169 | 0.943 |
| 30s | none | 0.906 | 1.145 | 0.985 |
| raw | 30s | 0.271 | 0.344 | 0.999 |
| raw | none | 0.133 | 0.167 | 1.000 |

## Transform Evidence
| Granularity | Transform Name | Mean Mae | Mean Rmse | Mean R2 |
|---|---|---|---|---|
| 1min | first_difference | 2.095 | 2.617 | 0.918 |
| 1min | level | 1.873 | 2.359 | 0.934 |
| 1min | second_difference | 2.294 | 2.894 | 0.898 |
| 30s | first_difference | 1.434 | 1.804 | 0.958 |
| 30s | level | 0.977 | 1.237 | 0.983 |
| 30s | second_difference | 1.530 | 1.930 | 0.952 |
| raw | first_difference | 0.168 | 0.210 | 0.999 |
| raw | level | 0.220 | 0.284 | 0.999 |
| raw | second_difference | 0.218 | 0.274 | 0.999 |

## Learning-Rate Evidence
| Learning Rate Init | Mean Mae | Mean Rmse | Mean R2 |
|---|---|---|---|
| 0.0001 | 1.110 | 1.393 | 0.966 |
| 0.001 | 1.230 | 1.550 | 0.958 |
| 0.005 | 1.249 | 1.578 | 0.957 |
| 0.010 | 1.214 | 1.527 | 0.960 |

## Next Stage
- Use the selected combinations as the reduced candidate set for Stage 2 horizon-impact testing.
- Stage 1 remains a `1step` screening task; the project-objective horizon is `3min`. At that horizon, forecast steps are: raw=36, 30s=6, 1min=3.
- One-step results justify preprocessing and candidate reduction; they should not be presented as the final `3min` forecasting result.