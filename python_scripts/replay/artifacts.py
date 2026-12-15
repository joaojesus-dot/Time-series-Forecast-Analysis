"""Write replay tables and their corresponding manifests."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..forecasting.artifacts import replay_csv_bytes, replay_json_value, write_csv_output
from ..reports.replay import (
    build_boiler_replay_report,
    build_replay_comparison_report,
    build_synthetic_replay_report,
)
from .core import Decision, Forecast

FORECAST_COLUMNS = ("issued_at", "target_at", "forecast_c")
REPLAY_COLUMNS = (*FORECAST_COLUMNS, "observed_c", "residual_c", "abs_error_c", "status")


def write_boiler_replay(
    output_dir: Path,
    forecasts: list[Forecast],
    decisions: list[Decision],
    manifest: dict[str, Any],
    has_timezone: bool,
) -> None:
    # Keep the boiler CSV format used by the other stages. Synthetic exports use the standard library.
    import pandas as pd

    def format_time(at: datetime | None) -> str | None:
        if at is None:
            return None
        return (at if has_timezone else at.replace(tzinfo=None)).isoformat()

    forecast_rows = [
        (format_time(row.issued_at), format_time(row.target_at), row.forecast_c)
        for row in forecasts
    ]
    decision_rows = [
        (
            format_time(row.issued_at), format_time(row.target_at), row.forecast_c,
            row.observed_c, row.residual_c, row.abs_error_c, row.status,
        )
        for row in decisions
    ]
    report = build_boiler_replay_report(manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary_dir:
        prepared = Path(temporary_dir)
        write_csv_output(pd.DataFrame(forecast_rows, columns=FORECAST_COLUMNS), prepared / "forecasts.csv")
        write_csv_output(pd.DataFrame(decision_rows, columns=REPLAY_COLUMNS), prepared / "replay.csv")
        (prepared / "report.md").write_text(report, encoding="utf-8", newline="\n")
        names = ("forecasts.csv", "replay.csv", "report.md")
        artifact_hashes = {name: hashlib.sha256((prepared / name).read_bytes()).hexdigest() for name in names}
        complete_manifest = {**manifest, "artifacts_sha256": artifact_hashes}
        (prepared / "manifest.json").write_text(json.dumps(complete_manifest, indent=2) + "\n", encoding="utf-8")
        # Replace the manifest last so its hashes describe the completed export.
        for name in (*names, "manifest.json"):
            (prepared / name).replace(output_dir / name)


def write_synthetic_replay(result: dict[str, Any], output: Path, seed: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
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
            artifacts[name] = replay_csv_bytes(rows, list(rows[0]))
    artifacts["metrics.json"] = json_text(result["metrics"]).encode("utf-8")
    artifacts["report.md"] = build_synthetic_replay_report(result["metrics"], seed).encode("utf-8")
    manifest = {
        "seed": seed, "generator": "python_scripts.replay.demo.synthetic_sample",
        "provenance": "Original fictional formula; no third-party records, weather, or fitted real-data parameters.",
        "artifacts_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in artifacts.items()},
    }
    artifacts["manifest.json"] = json_text(manifest).encode("utf-8")
    for name, data in artifacts.items():
        (output / name).write_bytes(data)


def write_replay_comparison(
    results: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    support: dict[str, int],
    output: Path,
    environment: dict[str, Any],
    max_steps: int,
    seed: int,
    checks: dict[str, list[dict[str, Any]]],
    duration: float,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name, result in results.items():
        directory = output / name
        directory.mkdir(exist_ok=True)
        for filename, records in (
            ("forecasts.csv", result["forecasts"]),
            ("replay.csv", result["decisions"]),
        ):
            write_replay_csv(directory / filename, [asdict(record) for record in records])
        write_replay_csv(directory / "event_scores.csv", result["event_scores"])
        (directory / "metrics.json").write_text(json_text(result["metrics"]), encoding="utf-8")
        (directory / "model.json").write_text(json_text(result.get("model_metadata", {})), encoding="utf-8")

    write_replay_csv(output / "comparison.csv", rows)
    (output / "comparison.json").write_text(json_text({"support": support, "rows": rows}), encoding="utf-8")
    (output / "causality_checks.json").write_text(json_text(checks), encoding="utf-8")
    environment = {**environment, "comparison_wall_seconds": duration}
    (output / "environment.json").write_text(json_text(environment), encoding="utf-8")
    persistence = results["persistence"]
    sample = [{"timestamp": row.at, "value_c": row.value_c} for row in persistence["observations"]]
    write_replay_csv(output / "sample.csv", sample)
    write_replay_csv(output / "events.csv", [asdict(event) for event in persistence["events"]])
    report = build_replay_comparison_report(rows, support, seed, max_steps, duration)
    (output / "report.md").write_text(report, encoding="utf-8")
    manifest = {
        "seed": seed,
        "model_names": list(results),
        "max_steps": max_steps,
        "artifacts_sha256": {
            path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        },
    }
    (output / "manifest.json").write_text(json_text(manifest), encoding="utf-8")


def json_text(value: Any) -> str:
    """Keep the original sorted keys and UTC timestamp encoding for synthetic artifacts."""
    return json.dumps(value, indent=2, sort_keys=True, default=replay_json_value) + "\n"


def read_replay_csv(path: Path) -> list[dict[str, str]]:
    """Load a saved replay table while retaining blank fields."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_replay_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_bytes(replay_csv_bytes(rows, list(rows[0])))
