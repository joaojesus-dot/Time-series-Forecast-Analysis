"""Run the recovered univariate model families through the same causal replay."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import time
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from statistics import mean

from .__main__ import csv_bytes, serializable
from .core import Decision, Event, Forecast, Observation, Protocol, event_metrics, run_experiment, synthetic_sample, within_block
from .legacy_models import (
    FittedForecaster, configure_cpu, historical_specs, issue_at, issue_stream, legacy_root,
)


def paired_errors(predictions: dict[str, dict]) -> tuple[set, dict]:
    """Score precisely the same targets, including the persistence reference."""
    common = set.intersection(*(set(rows) for rows in predictions.values()))
    if not common or 'persistence' not in predictions:
        raise ValueError('Comparison needs a persistence reference and common targets.')
    baseline = mean(abs(actual - forecast) for actual, forecast in
                    (predictions['persistence'][at] for at in sorted(common)))
    output = {}
    for name, rows in predictions.items():
        errors = [rows[at][0] - rows[at][1] for at in sorted(common)]
        if any(rows[at][0] != predictions['persistence'][at][0] for at in common):
            raise ValueError('Models disagree about the observed target values.')
        mae = mean(abs(error) for error in errors)
        output[name] = {'paired_test_mae_c': mae, 'paired_test_rmse_c': math.sqrt(mean(error**2 for error in errors)),
                        'paired_targets': len(common), 'persistence_paired_mae_c': baseline,
                        'mae_skill_vs_persistence': 1 - mae / baseline if baseline else None}
    return common, output


def summarize(results: dict, protocol: Protocol) -> tuple[list[dict], dict]:
    end = results['persistence']['observations'][-1].at + timedelta(seconds=protocol.step_seconds)
    pairs = {name: {row.target_at: (row.observed_c, row.forecast_c)
                    for row in within_block(result['decisions'], protocol.validation_end, end)}
             for name, result in results.items()}
    common, errors = paired_errors(pairs)
    common_decisions = set.intersection(*(
        {row.target_at for row in result['decisions']
         if row.target_at >= protocol.validation_end and row.alert is not None}
        for result in results.values()))
    events = [event for event in results['persistence']['events'] if event.start_at >= protocol.validation_end]
    rows = []
    for name, result in results.items():
        masked = [row if row.target_at in common_decisions else replace(row, alert=None)
                  for row in result['decisions'] if row.target_at >= protocol.validation_end]
        detection, _ = event_metrics(masked, events, protocol)
        normal_alert_slots = sum(row.alert is True and not any(
            event.start_at <= row.target_at < event.end_at for event in events) for row in masked)
        normal = [at for at in common if not any(event.start_at <= at < event.end_at for event in events)]
        event_times = sorted(common - set(normal))
        subset_mae = lambda times: mean(abs(pairs[name][at][0]-pairs[name][at][1]) for at in times) if times else None
        metadata = result.get('model_metadata', {})
        rows.append({'model': name, **errors[name],
                     'paired_normal_mae_c': subset_mae(normal), 'paired_event_mae_c': subset_mae(event_times),
                     'native_test_mae_c': result['metrics']['test_mae_c'],
                     'native_test_pairs': result['metrics']['test_forecast_pairs'],
                     'threshold_c': result['metrics']['threshold_c'],
                     'common_events_detected': detection['events_detected'],
                     'common_events_total': detection['events_total'],
                     'common_detection_delay_seconds': detection['detection_delays_seconds'][0] if detection['detection_delays_seconds'] else None,
                     'common_false_alert_episodes': detection['false_alert_episodes'],
                     'common_normal_alert_minutes': normal_alert_slots * protocol.step_seconds / 60,
                     'common_normal_alert_fraction': (normal_alert_slots * protocol.step_seconds / 3600
                                                       / detection['normal_evaluable_hours']
                                                       if detection['normal_evaluable_hours'] else None),
                     'common_normal_hours': detection['normal_evaluable_hours'],
                     'common_false_alerts_per_normal_hour': detection['false_alert_episodes_per_normal_hour'],
                     'native_detector_coverage': result['metrics']['detector_coverage'],
                     'fit_seconds': metadata.get('fit_seconds', 0.),
                     'prediction_seconds_p95': metadata.get('prediction_seconds_p95')})
    return rows, {'paired_forecast_targets': len(common), 'paired_normal_targets': len(normal),
                  'paired_event_targets': len(event_times), 'common_detector_slots': len(common_decisions)}


def verify_future(model: FittedForecaster, observations: list) -> list[dict]:
    checks = []
    for index, label in ((560, 'normal'), (605, 'event'), (673, 'gap')):
        cutoff = observations[index].at
        changed = [row if row.at <= cutoff else replace(row, value_c=None if i % 2 else -999.)
                   for i, row in enumerate(observations)]
        original = issue_at(model, observations, index)
        altered = issue_at(model, changed, index)
        prefix = issue_at(model, observations[:index+1], index)
        if original != altered or original != prefix:
            raise AssertionError(f'Future data affected an issued prediction: {model.spec.name}, {label}')
        checks.append({'case': label, 'at': cutoff.isoformat(), 'unchanged_with_future_mutation': True,
                       'unchanged_with_truncated_prefix': True,
                       'forecast_available': original is not None})
    return checks


def write_outputs(results: dict, rows: list[dict], support: dict, output: Path,
                  environment: dict, max_steps: int, seed: int, checks: dict, duration: float) -> None:
    output.mkdir(parents=True, exist_ok=True)
    json_dump = lambda value: json.dumps(value, indent=2, sort_keys=True, default=serializable) + '\n'
    for name, result in results.items():
        directory = output / name
        directory.mkdir(exist_ok=True)
        for filename, values in [('forecasts.csv', result['forecasts']), ('replay.csv', result['decisions'])]:
            data = [asdict(value) for value in values]
            (directory / filename).write_bytes(csv_bytes(data, list(data[0])))
        (directory / 'metrics.json').write_text(json_dump(result['metrics']), encoding='utf-8')
        (directory / 'model.json').write_text(json_dump(result.get('model_metadata', {})), encoding='utf-8')
        event_rows = result['event_scores']
        (directory / 'event_scores.csv').write_bytes(csv_bytes(event_rows, list(event_rows[0])))
    (output / 'comparison.csv').write_bytes(csv_bytes(rows, list(rows[0])))
    (output / 'comparison.json').write_text(json_dump({'support': support, 'rows': rows}), encoding='utf-8')
    (output / 'causality_checks.json').write_text(json_dump(checks), encoding='utf-8')
    environment = {**environment, 'comparison_wall_seconds': duration}
    (output / 'environment.json').write_text(json_dump(environment), encoding='utf-8')
    sample = [{'timestamp': row.at, 'value_c': row.value_c} for row in results['persistence']['observations']]
    (output / 'sample.csv').write_bytes(csv_bytes(sample, list(sample[0])))
    event_rows = [asdict(event) for event in results['persistence']['events']]
    (output / 'events.csv').write_bytes(csv_bytes(event_rows, list(event_rows[0])))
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
    report = f'''# Historical model families in the CPU replay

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
    (output / 'report.md').write_text(report, encoding='utf-8')
    manifest = {'seed': seed, 'model_names': list(results), 'max_steps': max_steps,
                'artifacts_sha256': {path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in sorted(output.rglob('*')) if path.is_file() and path.name != 'manifest.json'}}
    (output / 'manifest.json').write_text(json_dump(manifest), encoding='utf-8')


def summarize_existing(output: Path) -> None:
    """Recompute evaluation from saved ledgers without fitting or predicting."""
    import csv
    import re
    from datetime import datetime
    parse_time = lambda text: datetime.fromisoformat(text) if text else None
    parse_number = lambda text: float(text) if text else None
    def read_csv(path):
        with path.open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))
    observations = [Observation(parse_time(row['timestamp']),parse_number(row['value_c']))
                    for row in read_csv(output/'sample.csv')]
    events = [Event(row['event_id'],parse_time(row['start_at']),parse_time(row['end_at']),row['description'])
              for row in read_csv(output/'events.csv')]
    manifest = json.loads((output/'manifest.json').read_text())
    results = {}
    for name in manifest['model_names']:
        directory = output/name
        decisions = [Decision(parse_time(row['target_at']),parse_time(row['issued_at']),
                    parse_number(row['observed_c']),parse_number(row['forecast_c']),
                    parse_number(row['residual_c']),parse_number(row['abs_error_c']),parse_number(row['threshold_c']),
                    row['exceeded']=='True' if row['exceeded'] else None,
                    row['alert']=='True' if row['alert'] else None,row['status']) for row in read_csv(directory/'replay.csv')]
        forecasts = [Forecast(parse_time(row['issued_at']),parse_time(row['target_at']),float(row['forecast_c']))
                     for row in read_csv(directory/'forecasts.csv')]
        scores = event_metrics([row for row in decisions if row.target_at>=Protocol().validation_end],events,Protocol())[1]
        results[name] = {'observations':observations,'events':events,'decisions':decisions,'forecasts':forecasts,
                         'metrics':json.loads((directory/'metrics.json').read_text()),
                         'model_metadata':json.loads((directory/'model.json').read_text()),'event_scores':scores}
    environment = json.loads((output/'environment.json').read_text())
    duration = environment.get('comparison_wall_seconds')
    if duration is None:
        duration = float(re.search(r'Total comparison wall time: ([0-9.]+) seconds',
                                   (output/'report.md').read_text()).group(1))
    checks = json.loads((output/'causality_checks.json').read_text())
    rows,support = summarize(results,Protocol())
    write_outputs(results,rows,support,output,environment,manifest['max_steps'],manifest['seed'],checks,duration)
    print(f'Recomputed evaluation from saved ledgers: {output.resolve()}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/cpu_model_comparison'))
    parser.add_argument('--max-steps', type=int, default=5000)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--seed', type=int, default=20261109)
    parser.add_argument('--models', nargs='+', help='Optional subset; persistence is always included.')
    parser.add_argument('--summarize-existing', action='store_true', help='Recompute metrics from saved ledgers only.')
    args = parser.parse_args()
    if args.summarize_existing:
        summarize_existing(args.output)
        return
    if args.max_steps <= 0:
        parser.error('--max-steps must be positive')
    started = time.perf_counter()
    environment = configure_cpu(args.threads)
    environment['packages'] = {name: importlib.metadata.version(name) for name in (
        'torch', 'neuralforecast', 'statsforecast', 'numpy', 'pandas', 'scipy', 'pytorch-lightning')}
    environment['legacy_sources_sha256'] = {
        name: hashlib.sha256((legacy_root()/name).read_bytes()).hexdigest()
        for name in ('python_scripts/config/boiler_forecasting.json',
                     'python_scripts/models/ets/__init__.py', 'python_scripts/models/mlp/__init__.py',
                     'python_scripts/models/lstm/__init__.py', 'python_scripts/models/arimax/arima.py')}
    specifications = historical_specs(args.max_steps)
    if args.models:
        unknown = set(args.models) - {'persistence', *(spec.name for spec in specifications)}
        if unknown:
            parser.error(f'Unknown models: {sorted(unknown)}')
        specifications = [spec for spec in specifications if spec.name in args.models]
    observations, events = synthetic_sample(args.seed)
    protocol = Protocol()
    training = [row for row in observations if row.at < protocol.train_end]
    results = {'persistence': run_experiment(observations, events, protocol)}
    checks = {}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'declared_specs.json').write_text(json.dumps([asdict(spec) for spec in specifications], indent=2) + '\n')
    for spec in specifications:
        print(f'Starting {spec.name}: fitting train-only on CPU.', flush=True)
        model = FittedForecaster(spec, protocol, training)
        print(f'{spec.name}: fit completed in {model.fit_seconds:.2f} s; issuing forecasts.', flush=True)
        ledger = issue_stream(model, observations)
        result = run_experiment(observations, events, protocol, issued_forecasts=ledger, model_name=spec.name)
        result['model_metadata'] = model.metadata()
        checks[spec.name] = verify_future(model, observations)
        results[spec.name] = result
        print(f"Completed {spec.name}: native MAE={result['metrics']['test_mae_c']:.6f} C, "
              f"events={result['metrics']['events_detected']}/{result['metrics']['events_total']}, "
              f"false episodes={result['metrics']['false_alert_episodes']}", flush=True)
        # Save after each complete model, so interruption cannot erase evidence.
        rows, support = summarize(results, protocol)
        write_outputs(results, rows, support, args.output, environment, args.max_steps,
                      args.seed, checks, time.perf_counter()-started)
    if not specifications:
        rows, support = summarize(results, protocol)
        write_outputs(results, rows, support, args.output, environment, args.max_steps,
                      args.seed, checks, time.perf_counter()-started)
    print(f'Comparison complete: {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
