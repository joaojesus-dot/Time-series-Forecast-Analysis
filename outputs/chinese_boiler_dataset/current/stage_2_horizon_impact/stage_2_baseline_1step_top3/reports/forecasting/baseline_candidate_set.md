# Baseline Candidate Set

## Scope
- Target variable: `TE_8313B.AV_0#`.
- Forecast horizon: `1step`.
- Lookback window: `3min`.
- Candidates are inherited from Stage 1; this run does not re-select preprocessing candidates.
- A `1step` horizon is evaluated across the whole test split; it is one row ahead per timestamp, not a single forecast point.
- Because row duration differs by granularity, raw, 30s, and 1min one-step metrics should not be treated as the same real-time horizon.

## Candidate Set
| Granularity | Candidate Label | Selected Role | Transform Name | Training Smoothing Window | Learning Rate Init | Mae | Rmse | R2 | Horizon Steps | Forecast Output Scale |
|---|---|---|---|---|---|---|---|---|---|---|
| 1min | 1min_d1_smooth_none | best_project_horizon_1min_candidate | first_difference | none | 0.0001 | 0.141 | 0.177 | 0.960 | 1 | scaled |
| 30s | 30s_d0_smooth_none | best_project_horizon_30s_candidate | level | none | 0.0001 | 0.100 | 0.126 | 0.980 | 1 | scaled |
| raw | raw_d1_smooth_none | best_project_horizon_raw_candidate | first_difference | none | 0.0001 | 0.010 | 0.012 | 1.000 | 1 | scaled |

## Interpretation
- This simple one-hidden-layer MLP is a baseline used to isolate horizon impact.
- Stage 2 compares the same selected candidates at `1step` and at the project `3min` horizon.
- Advanced model selection belongs to Stage 3; these baseline results define the difficulty of the corrected horizon.