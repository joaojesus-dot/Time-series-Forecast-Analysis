# Stage 2 Horizon Impact Report

## Purpose
- Stage 1 was a useful preprocessing screen, but its `1step` horizon was not a common real-time horizon across granularities.
- Stage 2 reruns the same simple MLP baseline on the same selected candidate per granularity at `1step` and at the project `3min` horizon.
- This isolates the cost of moving from an easy one-step task to the operational 3-minute forecasting task.

## Candidate Set
- `raw_d1_smooth_none`: raw cadence, first-difference target, no smoothing.
- `30s_d0_smooth_none`: 30-second aggregation, level target, no smoothing.
- `1min_d1_smooth_none`: 1-minute aggregation, first-difference target, no smoothing.

## Horizon Impact Summary
| Granularity | Candidate Label | R2 1Step | R2 3Min | R2 Drop | Mae 1Step | Mae 3Min | Mae Increase Factor | Rmse Increase Factor | Training Seconds 1Step | Training Seconds 3Min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1min | 1min_d1_smooth_none | 0.960 | 0.810 | 0.150 | 0.141 | 0.303 | 2.149 | 2.168 | 62.090 | 92.594 |
| 30s | 30s_d0_smooth_none | 0.980 | 0.802 | 0.178 | 0.100 | 0.311 | 3.117 | 3.117 | 61.758 | 168.677 |
| raw | raw_d1_smooth_none | 1.000 | 0.803 | 0.197 | 0.010 | 0.310 | 32.274 | 32.461 | 80.909 | 32022.668 |

## Findings
- The one-step baseline was too optimistic, especially for raw data.
- At a common 3-minute horizon, all three candidates converge to a much harder problem around R2 0.80-0.81.
- `1min_d1_smooth_none` has the strongest Stage 2 evidence because it keeps the highest 3-minute R2 and the smallest degradation from one-step to 3-minute forecasting.
- Raw keeps excellent one-step metrics but suffers the largest relative error increase, so it is not the most reliable candidate for the operational horizon.

## Decision For Later Stages
- The cleanest project story is to carry only `1min_d1_smooth_none` forward as the primary dataset candidate after Stage 2.
- The already-run Stage 3 results for raw and 30s can remain as supporting exploratory evidence, but they should not drive the main final narrative.
- The recommended main path is: Stage 3/4 model comparison should prioritize the `1min` candidate, then use advanced models to test whether model choice improves the 3-minute forecast.

## Supporting Artifacts
- `metrics/horizon_impact_summary.csv`: numeric 1step-vs-3min comparison.
- `metrics/defense_r2_drop_by_granularity.png`: R2 drop by candidate.
- `metrics/defense_error_increase_factor.png`: MAE/RMSE increase factors.
- `forecast_windows/`: one-step versus 3-minute forecast overlays per candidate.
- `error_distribution/`: absolute error distributions by horizon.