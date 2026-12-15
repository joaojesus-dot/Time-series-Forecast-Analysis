"""Format the boiler and optional synthetic replay reports from computed metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_boiler_replay_report(manifest: dict[str, Any]) -> str:
    relative_input = Path(manifest["input"])
    target = manifest["target_column"]
    mae_c = manifest["mae_c"]
    coverage = manifest["coverage"]
    scored_pairs = manifest["scored_pairs"]
    possible_pairs = manifest["possible_pairs"]
    mae_text = f"{mae_c:.6f} ?C" if mae_c is not None else "Unavailable"
    coverage_text = f"{coverage:.1%}" if coverage is not None else "Unavailable"
    return f"""# Stage 5 ? Boiler persistence replay

Input: `{relative_input.as_posix()}`. Target: `{target}` (?C).
Sampling interval: {manifest['sampling_interval_seconds']} seconds. Forecast horizon: {manifest['forecast_horizon_seconds']} seconds.
Timestamp basis: {manifest['timestamp_basis']}.

| Metric | Value |
| --- | ---: |
| MAE | {mae_text} |
| Scored / possible pairs | {scored_pairs} / {possible_pairs} |
| Coverage | {coverage_text} |

Persistence uses the reading available at issue time. At each target time,
the residual is the observed value minus the forecast. Missing readings and
forecasts remain visible in the trace. Coverage excludes the initial horizon,
when no forecasts from this run can have arrived. This run evaluates forecast
error and availability.
"""


def build_synthetic_replay_report(metrics: dict[str, Any], seed: int) -> str:
    return f"""# Offline CPU replay — synthetic demonstration

Seed: `{seed}`. Sampling: 30 seconds. Forecast horizon: 180 seconds.
Training: 00:00–03:00 UTC; validation: 03:00–04:30; test: 04:30–06:00.
Date: 1 January 2026 (fictional timestamps).

| Test result | Value |
| --- | ---: |
| Persistence MAE | {metrics['test_mae_c']:.6f} °C |
| Scored / possible within-test forecast pairs | {metrics['test_forecast_pairs']} / {metrics['test_possible_within_block_pairs']} |
| Forecast coverage | {metrics['test_forecast_coverage']:.1%} |
| Calibrated residual threshold | {metrics['threshold_c']:.6f} °C |
| Detected / injected episodes | {metrics['events_detected']} / {metrics['events_total']} |
| Detection delay (seconds) | {metrics['detection_delays_seconds']} |
| Alert episodes / false alert episodes | {metrics['alert_episodes']} / {metrics['false_alert_episodes']} |
| False episodes per evaluable normal hour | {metrics['false_alert_episodes_per_normal_hour']:.6f} |
| Evaluable normal hours | {metrics['normal_evaluable_hours']:.6f} |
| Detector coverage | {metrics['detector_coverage']:.1%} |

The rule requires a full window of three consecutive valid errors, at least two
above the threshold. Missing readings or forecasts reset the window. An empty
alert field means insufficient data or that calibration is still in progress.
The threshold is the 99.5th nearest-rank percentile of {metrics['calibration_pairs']}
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
probabilities, or a fifteen-minute warning model.
"""


def build_replay_comparison_report(
    rows: list[dict[str, Any]],
    support: dict[str, int],
    seed: int,
    max_steps: int,
    duration: float,
) -> str:
    header = '| Model | Paired MAE °C | Change vs persistence | Detected | Delay s | False episodes | Normal alert min | Fit s | Inference p95 ms |\n'
    table = header + '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for row in rows:
        skill = row['mae_skill_vs_persistence']
        change = f'{skill:+.1%}' if skill is not None else 'undefined'
        delay = row['common_detection_delay_seconds']
        inference = row['prediction_seconds_p95']
        inference_text = f'{inference*1000:.2f}' if inference is not None else 'not timed'
        table += (f"| {row['model']} | {row['paired_test_mae_c']:.6f} | {change} | "
                  f"{row['common_events_detected']}/{row['common_events_total']} | "
                  f"{delay if delay is not None else 'not detected'} | {row['common_false_alert_episodes']} | "
                  f"{row['common_normal_alert_minutes']:.1f} | "
                  f"{row['fit_seconds']:.2f} | {inference_text} |\n")
    return f'''# Historical model families in the CPU replay

Executed on wholly fictional data with seed {seed}. All models issue a forecast
at t for exactly t + 180 seconds. No test result was used to choose a setting.

{table}

Positive change means lower MAE than persistence; negative change means worse.
All forecast errors above use the same **{support['paired_forecast_targets']} target instants**
({support['paired_normal_targets']} normal, {support['paired_event_targets']} within the injected event).
The alert comparison uses {support['common_detector_slots']} decision slots available to every model.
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
  128 windows per batch and **{max_steps} optimizer steps**. The historical GPU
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
Total comparison wall time: {duration:.2f} seconds. The environment and each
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
'''
