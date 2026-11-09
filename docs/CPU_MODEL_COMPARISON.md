# Historical model families in the causal CPU replay

Version 0.1.0, November 2026. All new comparison results use a wholly fictional
series. The real boiler data and historical grids are separate.

## Declared model configurations

| Name | Configuration |
| --- | --- |
| persistence | Current reading carried exactly 180 seconds ahead; no fit |
| arima | Previous default ARIMA(1,0,1), no seasonality, CSS-ML |
| ses | Existing fixed-parameter routine, alpha 0.5 |
| holt | Existing fixed-parameter routine, alpha 0.5, beta 0.1 |
| auto_ets | Previous AutoETS ZZN family; structure selected on training only |
| mlp_6 / mlp_16 | Previous two-layer MLP widths 6 and 16 |
| lstm_1 / lstm_2 | Previous LSTM depths 1 and 2, width 6, matching decoder |

All issue forecasts for six 30-second steps ahead, using information available
at issue time. Added models require six consecutive valid readings after a gap.
Neural learning rate is 0.01, seed 42, with 5000 optimizer steps and 128 sampled
windows per batch. These CPU settings were declared before the first complete
comparison. Validation/test outcomes did not select a model or setting.

SES/Holt call the original fixed routines. Neural dimensions come from the
original project's architecture selectors and configuration. ARIMA/AutoETS use
StatsForecast 2.0.3; the neural variants use NeuralForecast 3.1.7 and
Torch 2.11.0+cpu. Fitted coefficients and neural weights use the synthetic
training block only. Statistical filtering states subsequently update with the
observed prefix while coefficients remain fixed. Neural global scaling uses
training only, and weights remain fixed during validation and test.

## Comparable evaluation

Training is 00:00–03:00 UTC, validation 03:00–04:30, and test 04:30–06:00.
Each model gets its own validation residual threshold, with the same 99.5th
nearest-rank percentile rule and 0.5 °C floor. Every threshold is fixed before
test decisions. Detection requires two exceedances in a complete window of
three consecutive valid residuals. Gaps reset the window.

The principal forecast comparison intersects the actual target timestamps
available to all nine configurations: 157 targets, including 127 normal and
30 within the injected event. The detector comparison uses 159 common decision
slots. Native per-model errors and coverage are reported separately.

Event delay uses the first alert inside an annotated event. False alert episodes
are entire contiguous alert runs with no event overlap. Normal alert minutes
count every alerting reading outside the event, including the continuation of
an event-overlapping alert after recovery. Reporting both avoids hiding prolonged
alerts behind an episode count of zero.

See the [complete report](../examples/cpu_model_comparison/report.md),
[comparison CSV](../examples/cpu_model_comparison/comparison.csv),
[declared settings](../examples/cpu_model_comparison/declared_specs.json),
[future-mutation checks](../examples/cpu_model_comparison/causality_checks.json),
and [all-model replay figure](../examples/cpu_model_comparison/replay_all_models.png).
Each model folder contains issued forecasts, decisions, metrics, event scores
and fit metadata. The manifest hashes the numerical artifacts; figures are
generated separately.

## Interpretation and limits

Persistence has the lowest paired overall MAE in this fixture, approximately
0.890 °C. A single-layer LSTM has the lowest error outside the event,
approximately 0.202 °C, but its event-period error is approximately 8.265 °C.
All configurations detect the event in 30 seconds. This is a useful behavioural
comparison on a constructed example, not evidence for selecting a model for a
physical installation.

Historical GPU batches contained 4096 windows and training could reach 12000
steps. This CPU adaptation uses 128 and 5000 respectively. The historical boiler
leaderboard, hyperparameter grids, ARIMAX and multivariate LSTM have not been
reproduced here. A future-event risk model remains subsequent work.

## Verification

The release includes ten standard-library replay tests, twelve comparison tests,
and 45 historical forecasting tests. Checks include exact issue/target timing,
split purging, labels excluded from decisions, gap resets, fair scoring support,
train-only fits, real CPU neural execution, unchanged weights/coefficients during
prediction, and no effect from changing future readings or truncating the input.
The full comparison independently checks three issue points for each of the
eight added model configurations, giving 24 future-mutation/prefix checks.

The release uses the committed historical model/plotting modules, without the
six unrelated local plotting rewrites. See [release validation](RELEASE_VALIDATION.md)
for the fresh-install and clean-checkout results.
