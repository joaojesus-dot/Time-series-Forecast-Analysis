# Baseline Candidate Set

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `3min`.
- Lookback window: `3min`.
- Candidates are inherited from Stage 1; this run does not re-select preprocessing candidates.
- This run uses a common real-time horizon: `3min`.
- At that horizon, forecast steps are: raw=36, 30s=6, 1min=3.

## Candidate Set
| Granularity | Candidate Label | Selected Role | Transform Name | Training Smoothing Window | Learning Rate Init | Mae | Rmse | R2 | Horizon Steps | Forecast Output Scale |
|---|---|---|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | best_project_horizon_1min_candidate | first_difference | none | 0.0001 | 0.303 | 0.384 | 0.810 | 3 | scaled |
| 30s | 30s_d0_smooth_none | best_project_horizon_30s_candidate | level | none | 0.0001 | 0.311 | 0.393 | 0.802 | 6 | scaled |
| raw | raw_d1_smooth_none | best_project_horizon_raw_candidate | first_difference | none | 0.0001 | 0.310 | 0.392 | 0.803 | 36 | scaled |

## Interpretation
- This simple one-hidden-layer MLP is a baseline used to isolate horizon impact.
- Stage 2 compares the same selected candidates at `1step` and at the project `3min` horizon.
- Advanced model selection belongs to Stage 3; these baseline results define the difficulty of the corrected horizon.