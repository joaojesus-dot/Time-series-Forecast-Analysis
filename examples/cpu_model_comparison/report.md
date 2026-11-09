# Historical model families in the CPU replay

Executed on wholly fictional data with seed 20261109. All models issue a forecast
at t for exactly t + 180 seconds. No test result was used to choose a setting.

| Model | Paired MAE °C | Change vs persistence | Detected | Delay s | False episodes | Normal alert min | Fit s | Inference p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| persistence | 0.889979 | +0.0% | 1/1 | 30.0 | 1 | 4.0 | 0.00 | not timed |
| arima | 0.931426 | -4.7% | 1/1 | 30.0 | 1 | 4.5 | 0.03 | 3.28 |
| ses | 1.007313 | -13.2% | 1/1 | 30.0 | 1 | 5.5 | 0.00 | 0.55 |
| holt | 1.556867 | -74.9% | 1/1 | 30.0 | 0 | 17.0 | 0.00 | 0.73 |
| auto_ets | 1.974408 | -121.8% | 1/1 | 30.0 | 3 | 15.5 | 0.08 | 0.59 |
| mlp_6 | 1.138070 | -27.9% | 1/1 | 30.0 | 0 | 4.0 | 47.43 | 64.33 |
| mlp_16 | 1.221199 | -37.2% | 1/1 | 30.0 | 0 | 6.0 | 47.84 | 37.84 |
| lstm_1 | 1.742482 | -95.8% | 1/1 | 30.0 | 0 | 4.0 | 65.94 | 45.78 |
| lstm_2 | 1.792069 | -101.4% | 1/1 | 30.0 | 0 | 4.5 | 88.43 | 29.46 |


Positive change means lower MAE than persistence; negative change means worse.
All forecast errors above use the same **157 target instants**
(127 normal, 30 within the injected event).
The alert comparison uses 159 decision slots available to every model.
`comparison.csv` also reports each model's native MAE, coverage, normal/event
errors, threshold and exposure. These are distinct from the paired comparison.
Normal alert minutes count alerting readings outside the annotated event,
including the part of an event-overlapping alert that continues after recovery.
Thus zero false *episodes* does not imply zero false-alert time.

## Protocol and implementation

- Same six-hour sample, chronological 3 h train / 1.5 h validation / 1.5 h test,
  30-second cadence, injected step, gap, 99.5% validation error quantile with
  0.5 °C floor, and two-of-three detection rule as the persistence demonstration.
- The statistical model coefficients, neural weights and global scaling
  statistics are fitted before 03:00 UTC. The detector threshold becomes
  available at 04:30. No fitting or hyperparameter search uses the test block.
- SES/Holt call the existing project's fixed-parameter routines unchanged.
  Their representative alpha=0.5 and beta=0.1 were declared before running.
  ARIMA uses the previous default (1,0,1), CSS-ML; AutoETS uses the previous ZZN
  family and selects its structure on training only. StatsForecast `forward`
  updates filtering states with the observed prefix, keeping fitted coefficients.
- MLP uses both previous two-layer widths (6 and 16). LSTM uses both previous
  depths (1 and 2), width 6 and matching decoder. They use the previous 30-second
  level candidate, six-step lookback, learning rate 0.01 and random seed 42.
- Neural training is CPU-only, float32, one device, zero loader workers,
  128 windows per batch and **5000 optimizer steps**. The historical GPU
  grids used 4096 windows and 5000–12000 steps. This is a declared CPU adaptation
  on a new sample, not a reproduction of the old boiler leaderboard.
- Neural inputs are standardized using training statistics only; the backend's
  scaler is identity. The final predicted horizon is converted back to °C.
- The existing retrospective orchestrator is not executed: the adapter passes
  only the observations available at each issue time. Neural inference consumes
  the final six valid readings; statistical filters consume the contiguous
  observed prefix. A gap discards pre-gap context for all added models; six
  valid readings are required before a new forecast can be issued.
- Future-mutation and truncated-prefix checks passed at a normal point, inside
  the event, and during the gap for every added model. The general replay tests
  separately cover the decision stream, model-specific thresholds and timing.

The fit/inference timings are measured wall-clock durations on this computer,
not a standardized benchmark. Cold statistical fitting can include Numba JIT.
Total comparison wall time: 322.51 seconds. The environment and each
model's settings, train-data hash and warnings are saved alongside its ledger.

## Interpretation and limits

This comparison includes one constructed episode. Forecast error and event
detection answer different questions: a model can reduce normal error while
producing more alerts or adapting differently to a level shift. The event has
no precursor and this work does not estimate a future failure probability.

ARIMAX and multivariate LSTM are not scored on this univariate fixture: it has
no independent contextual sensors with established availability times. Their
integration requires those inputs and remains separate from this comparison.
The full historical hyperparameter grids and original boiler results were not
rerun. Fifteen-minute event-onset risk, AGV, SQL and Tableau remain later work.
