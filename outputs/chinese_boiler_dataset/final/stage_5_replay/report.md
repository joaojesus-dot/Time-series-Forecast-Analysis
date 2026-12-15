# Stage 5 ? Boiler persistence replay

Input: `derived/subset_B_1min.csv`. Target: `TE_8313B.AV_0#` (?C).
Sampling interval: 60 seconds. Forecast horizon: 180 seconds.
Timestamp basis: source wall time (timezone unspecified).

| Metric | Value |
| --- | ---: |
| MAE | 3.278513 ?C |
| Scored / possible pairs | 7197 / 7197 |
| Coverage | 100.0% |

Persistence uses the reading available at issue time. At each target time,
the residual is the observed value minus the forecast. Missing readings and
forecasts remain visible in the trace. Coverage excludes the initial horizon,
when no forecasts from this run can have arrived. This run evaluates forecast
error and availability.
