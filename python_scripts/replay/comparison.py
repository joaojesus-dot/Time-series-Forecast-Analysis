"""Run the recovered univariate model families through the same causal replay."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import time
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any

from ..forecasting.artifacts import DEFAULT_REPLAY_OUTPUT
from .artifacts import read_replay_csv, write_replay_comparison as write_outputs
from .core import Decision, Event, Forecast, Observation, Protocol, event_metrics, run_experiment, within_block
from .demo import synthetic_sample

if TYPE_CHECKING:
    from ..models.replay import FittedForecaster


def paired_errors(
    predictions: dict[str, dict[datetime, tuple[float, float]]],
) -> tuple[set[datetime], dict[str, dict[str, float | int | None]]]:
    """Score precisely the same targets, including the persistence reference."""
    if "persistence" not in predictions:
        raise ValueError("Comparison needs a persistence reference and common targets.")
    common = set.intersection(*(set(rows) for rows in predictions.values()))
    if not common:
        raise ValueError("Comparison needs a persistence reference and common targets.")

    reference = predictions["persistence"]
    targets = sorted(common)
    baseline = mean(abs(reference[at][0] - reference[at][1]) for at in targets)
    output = {}
    for name, rows in predictions.items():
        if any(rows[at][0] != reference[at][0] for at in targets):
            raise ValueError("Models disagree about the observed target values.")
        errors = [rows[at][0] - rows[at][1] for at in targets]
        mae = mean(abs(error) for error in errors)
        output[name] = {
            "paired_test_mae_c": mae,
            "paired_test_rmse_c": math.sqrt(mean(error**2 for error in errors)),
            "paired_targets": len(common),
            "persistence_paired_mae_c": baseline,
            "mae_skill_vs_persistence": 1 - mae / baseline if baseline else None,
        }
    return common, output


def summarize(
    results: dict[str, dict[str, Any]],
    protocol: Protocol,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Compare forecast errors and detector decisions on their shared test coverage."""
    persistence = results["persistence"]
    end = persistence["observations"][-1].at + timedelta(seconds=protocol.step_seconds)
    pairs = {
        name: {
            row.target_at: (row.observed_c, row.forecast_c)
            for row in within_block(result["decisions"], protocol.validation_end, end)
        }
        for name, result in results.items()
    }
    common_targets, errors = paired_errors(pairs)
    common_decisions = set.intersection(*(
        {
            row.target_at for row in result["decisions"]
            if row.target_at >= protocol.validation_end and row.alert is not None
        }
        for result in results.values()
    ))
    events = [event for event in persistence["events"] if event.start_at >= protocol.validation_end]

    def in_event(at: datetime) -> bool:
        return any(event.start_at <= at < event.end_at for event in events)

    normal_targets = sorted(at for at in common_targets if not in_event(at))
    event_targets = sorted(common_targets.difference(normal_targets))
    rows = []
    for name, result in results.items():
        decisions = [
            row if row.target_at in common_decisions else replace(row, alert=None)
            for row in result["decisions"] if row.target_at >= protocol.validation_end
        ]
        detection, _ = event_metrics(decisions, events, protocol)
        normal_alert_slots = sum(row.alert is True and not in_event(row.target_at) for row in decisions)
        normal_hours = detection["normal_evaluable_hours"]
        delays = detection["detection_delays_seconds"]
        metrics = result["metrics"]
        metadata = result.get("model_metadata", {})

        def subset_mae(targets: list[datetime]) -> float | None:
            if not targets:
                return None
            return mean(abs(pairs[name][at][0] - pairs[name][at][1]) for at in targets)

        rows.append({
            "model": name,
            **errors[name],
            "paired_normal_mae_c": subset_mae(normal_targets),
            "paired_event_mae_c": subset_mae(event_targets),
            "native_test_mae_c": metrics["test_mae_c"],
            "native_test_pairs": metrics["test_forecast_pairs"],
            "threshold_c": metrics["threshold_c"],
            "common_events_detected": detection["events_detected"],
            "common_events_total": detection["events_total"],
            "common_detection_delay_seconds": delays[0] if delays else None,
            "common_false_alert_episodes": detection["false_alert_episodes"],
            "common_normal_alert_minutes": normal_alert_slots * protocol.step_seconds / 60,
            "common_normal_alert_fraction": (
                normal_alert_slots * protocol.step_seconds / 3600 / normal_hours if normal_hours else None
            ),
            "common_normal_hours": normal_hours,
            "common_false_alerts_per_normal_hour": detection["false_alert_episodes_per_normal_hour"],
            "native_detector_coverage": metrics["detector_coverage"],
            "fit_seconds": metadata.get("fit_seconds", 0.0),
            "prediction_seconds_p95": metadata.get("prediction_seconds_p95"),
        })
    return rows, {
        "paired_forecast_targets": len(common_targets),
        "paired_normal_targets": len(normal_targets),
        "paired_event_targets": len(event_targets),
        "common_detector_slots": len(common_decisions),
    }


def verify_future(model: FittedForecaster, observations: list[Observation]) -> list[dict[str, Any]]:
    """Check that the issued forecast is independent of later observations."""
    from ..models.replay import issue_at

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


def summarize_existing(output: Path) -> None:
    """Recompute evaluation from saved ledgers without fitting or predicting."""
    def number(text: str) -> float | None:
        return float(text) if text else None

    def optional_bool(text: str) -> bool | None:
        return text == "True" if text else None

    def read_json(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    observations = [
        Observation(at=datetime.fromisoformat(row["timestamp"]), value_c=number(row["value_c"]))
        for row in read_replay_csv(output / "sample.csv")
    ]
    events = [
        Event(
            event_id=row["event_id"],
            start_at=datetime.fromisoformat(row["start_at"]),
            end_at=datetime.fromisoformat(row["end_at"]),
            description=row["description"],
        )
        for row in read_replay_csv(output / "events.csv")
    ]
    manifest = read_json(output / "manifest.json")
    protocol = Protocol()
    results = {}
    for name in manifest["model_names"]:
        directory = output / name
        decisions = [
            Decision(
                target_at=datetime.fromisoformat(row["target_at"]),
                issued_at=datetime.fromisoformat(row["issued_at"]) if row["issued_at"] else None,
                observed_c=number(row["observed_c"]),
                forecast_c=number(row["forecast_c"]),
                residual_c=number(row["residual_c"]),
                abs_error_c=number(row["abs_error_c"]),
                threshold_c=number(row["threshold_c"]),
                exceeded=optional_bool(row["exceeded"]),
                alert=optional_bool(row["alert"]),
                status=row["status"],
            )
            for row in read_replay_csv(directory / "replay.csv")
        ]
        forecasts = [
            Forecast(
                issued_at=datetime.fromisoformat(row["issued_at"]),
                target_at=datetime.fromisoformat(row["target_at"]),
                forecast_c=float(row["forecast_c"]),
            )
            for row in read_replay_csv(directory / "forecasts.csv")
        ]
        test_decisions = [row for row in decisions if row.target_at >= protocol.validation_end]
        _, event_scores = event_metrics(test_decisions, events, protocol)
        results[name] = {
            "observations": observations,
            "events": events,
            "decisions": decisions,
            "forecasts": forecasts,
            "metrics": read_json(directory / "metrics.json"),
            "model_metadata": read_json(directory / "model.json"),
            "event_scores": event_scores,
        }

    environment = read_json(output / "environment.json")
    duration = environment.get("comparison_wall_seconds")
    if duration is None:
        # Older archives kept this value only in their report.
        report = (output / "report.md").read_text(encoding="utf-8")
        match = re.search(r"Total comparison wall time: ([0-9.]+) seconds", report)
        if match is None:
            raise ValueError(f"{output}: replay comparison duration is missing.")
        duration = float(match[1])
    rows, support = summarize(results, protocol)
    checks = read_json(output / "causality_checks.json")
    write_outputs(results, rows, support, output, environment, manifest["max_steps"], manifest["seed"], checks, duration)
    print(f"Recomputed evaluation from saved ledgers: {output.resolve()}")


def parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_REPLAY_OUTPUT / "model_comparison")
    parser.add_argument('--max-steps', type=int, default=5000)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--seed', type=int, default=20261109)
    parser.add_argument('--models', nargs='+', help='Optional subset; persistence is always included.')
    parser.add_argument('--summarize-existing', action='store_true', help='Recompute metrics from saved ledgers only.')
    args = parser.parse_args()
    if not args.summarize_existing and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    return parser, args


def run_replay_comparison(
    output: Path,
    *,
    max_steps: int,
    threads: int,
    seed: int,
    requested_models: list[str] | None = None,
) -> None:
    """Fit the selected model families and evaluate their issued forecasts."""
    from ..models.replay import FittedForecaster, configure_cpu, historical_specs, issue_stream, legacy_root

    started = time.perf_counter()
    environment = configure_cpu(threads)
    environment["packages"] = {
        name: importlib.metadata.version(name)
        for name in ("torch", "neuralforecast", "statsforecast", "numpy", "pandas", "scipy", "pytorch-lightning")
    }
    source_root = legacy_root()
    environment["legacy_sources_sha256"] = {
        name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
        for name in (
            "python_scripts/config/boiler_forecasting.json",
            "python_scripts/models/ets/__init__.py",
            "python_scripts/models/mlp/__init__.py",
            "python_scripts/models/lstm/__init__.py",
            "python_scripts/models/arimax/arima.py",
        )
    }

    specifications = historical_specs(max_steps)
    if requested_models:
        unknown = set(requested_models) - {"persistence", *(spec.name for spec in specifications)}
        if unknown:
            raise argparse.ArgumentTypeError(f"Unknown models: {sorted(unknown)}")
        specifications = [spec for spec in specifications if spec.name in requested_models]

    observations, events = synthetic_sample(seed)
    protocol = Protocol()
    training = [row for row in observations if row.at < protocol.train_end]
    results = {"persistence": run_experiment(observations, events, protocol)}
    checks = {}
    output.mkdir(parents=True, exist_ok=True)
    (output / "declared_specs.json").write_text(
        json.dumps([asdict(spec) for spec in specifications], indent=2) + "\n", encoding="utf-8",
    )

    def save_comparison() -> None:
        rows, support = summarize(results, protocol)
        write_outputs(
            results, rows, support, output, environment, max_steps, seed, checks, time.perf_counter() - started,
        )

    for spec in specifications:
        print(f"Starting {spec.name}: fitting train-only on CPU.", flush=True)
        model = FittedForecaster(spec, protocol, training)
        print(f"{spec.name}: fit completed in {model.fit_seconds:.2f} s; issuing forecasts.", flush=True)
        ledger = issue_stream(model, observations)
        result = run_experiment(observations, events, protocol, issued_forecasts=ledger, model_name=spec.name)
        result["model_metadata"] = model.metadata()
        checks[spec.name] = verify_future(model, observations)
        results[spec.name] = result
        metrics = result["metrics"]
        print(
            f"Completed {spec.name}: native MAE={metrics['test_mae_c']:.6f} C, "
            f"events={metrics['events_detected']}/{metrics['events_total']}, "
            f"false episodes={metrics['false_alert_episodes']}",
            flush=True,
        )
        # Save after each complete model so an interruption preserves the completed runs.
        save_comparison()
    if not specifications:
        save_comparison()
    print(f"Comparison complete: {output.resolve()}")


def main() -> None:
    parser, args = parse_args()
    if args.summarize_existing:
        summarize_existing(args.output)
        return
    try:
        run_replay_comparison(
            args.output,
            max_steps=args.max_steps,
            threads=args.threads,
            seed=args.seed,
            requested_models=args.models,
        )
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
