"""Run with: python -m industrial_replay --output outputs/cpu_replay"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .core import run_experiment, synthetic_sample


def serializable(value):
    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "Z")
    raise TypeError(f"Unsupported value {type(value)}")


def csv_bytes(rows: list[dict], columns: list[str]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: serializable(value) if isinstance(value, datetime) else value
                         for key, value in row.items()})
    return buffer.getvalue().encode("utf-8")


def write_results(result: dict, output: Path, seed: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    m = result["metrics"]
    artifacts = {}
    tables = {
        "sample.csv": [{"timestamp": row.at, "value_c": row.value_c} for row in result["observations"]],
        "events.csv": [asdict(row) for row in result["events"]],
        "forecasts.csv": [asdict(row) for row in result["forecasts"]],
        "replay.csv": [asdict(row) for row in result["decisions"]],
        "event_scores.csv": result["event_scores"],
    }
    for name, rows in tables.items():
        if rows:
            artifacts[name] = csv_bytes(rows, list(rows[0]))
    artifacts["metrics.json"] = (json.dumps(m, default=serializable, indent=2, sort_keys=True) + "\n").encode()
    report = f"""# Offline CPU replay — synthetic demonstration

Seed: `{seed}`. Sampling: 30 seconds. Forecast horizon: 180 seconds.
Training: 00:00–03:00 UTC; validation: 03:00–04:30; test: 04:30–06:00.
Date: 1 January 2026 (fictional timestamps).

| Test result | Value |
| --- | ---: |
| Persistence MAE | {m['test_mae_c']:.6f} °C |
| Scored / possible within-test forecast pairs | {m['test_forecast_pairs']} / {m['test_possible_within_block_pairs']} |
| Forecast coverage | {m['test_forecast_coverage']:.1%} |
| Calibrated residual threshold | {m['threshold_c']:.6f} °C |
| Detected / injected episodes | {m['events_detected']} / {m['events_total']} |
| Detection delay (seconds) | {m['detection_delays_seconds']} |
| Alert episodes / false alert episodes | {m['alert_episodes']} / {m['false_alert_episodes']} |
| False episodes per evaluable normal hour | {m['false_alert_episodes_per_normal_hour']:.6f} |
| Evaluable normal hours | {m['normal_evaluable_hours']:.6f} |
| Detector coverage | {m['detector_coverage']:.1%} |

The rule requires a full window of three consecutive valid errors, at least two
above the threshold. Missing readings or forecasts reset the window. An empty
alert field means insufficient data or that calibration is still in progress.
The threshold is the 99.5th nearest-rank percentile of {m['calibration_pairs']}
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
"""
    artifacts["report.md"] = report.encode("utf-8")
    manifest = {
        "seed": seed, "generator": "industrial_replay.core.synthetic_sample",
        "provenance": "Original fictional formula; no third-party records, weather, or fitted real-data parameters.",
        "artifacts_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in artifacts.items()},
    }
    artifacts["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    for name, data in artifacts.items():
        (output / name).write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline, standard-library CPU replay on fictional sensor data.")
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--output", type=Path, default=Path("outputs/cpu_replay"))
    args = parser.parse_args()
    observations, events = synthetic_sample(args.seed)
    result = run_experiment(observations, events)
    write_results(result, args.output, args.seed)
    m = result["metrics"]
    print(f"Persistence MAE: {m['test_mae_c']:.6f} C | "
          f"events: {m['events_detected']}/{m['events_total']} | "
          f"false alert episodes: {m['false_alert_episodes']}")
    print(f"Artifacts: {args.output.resolve()}")


if __name__ == "__main__":
    main()
