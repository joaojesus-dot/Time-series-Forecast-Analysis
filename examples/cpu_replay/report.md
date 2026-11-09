# Offline CPU replay — synthetic demonstration

Seed: `20261109`. Sampling: 30 seconds. Forecast horizon: 180 seconds.
Training: 00:00–03:00 UTC; validation: 03:00–04:30; test: 04:30–06:00.
Date: 1 January 2026 (fictional timestamps).

| Test result | Value |
| --- | ---: |
| Persistence MAE | 0.865232 °C |
| Scored / possible within-test forecast pairs | 162 / 174 |
| Forecast coverage | 93.1% |
| Calibrated residual threshold | 0.682562 °C |
| Detected / injected episodes | 1 / 1 |
| Detection delay (seconds) | [30.0] |
| Alert episodes / false alert episodes | 2 / 1 |
| False episodes per evaluable normal hour | 0.895522 |
| Evaluable normal hours | 1.116667 |
| Detector coverage | 91.1% |

The rule requires a full window of three consecutive valid errors, at least two
above the threshold. Missing readings or forecasts reset the window. An empty
alert field means insufficient data or that calibration is still in progress.
The threshold is the 99.5th nearest-rank percentile of 174
within-validation errors, with a predeclared 0.5 °C floor. It first becomes
available at 04:30 UTC; no earlier alert uses it. Forecast scores exclude origins
whose three-minute targets cross a block boundary. Detection may use forecasts
already issued before the test boundary, which were available in real time.

The +9 °C step starts at 05:00 and ends at 05:15. The six missing readings run
from 05:36 through 05:38:30. The recovery step can trigger an additional alert:
this is a limitation of persistence. False alert episodes are contiguous runs
with no overlap with an annotated event, divided by valid normal exposure.
Event annotations are held outside the forecaster and detector.

This result demonstrates execution and causal ordering on one constructed
episode. It does not validate physical failures, robustness, calibrated risk
probabilities, or a fifteen-minute warning model. For the separate historical-family comparison on the same sample, run
`python -m industrial_replay.compare` with the optional CPU dependencies.
