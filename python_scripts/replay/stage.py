"""Run the historical boiler replay and publish its chronological trace."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import mean

import pandas as pd

from ..config import read_json_config
from ..forecasting.artifacts import REPLAY_STAGE_NAME, log_step
from ..preprocessing import build_feature_selection
from .artifacts import write_boiler_replay
from .core import Observation, Protocol, regular_grid, replay


def read_observations(
    source: Path,
    payload: bytes,
    timestamp_column: str,
    target_column: str,
) -> tuple[list[Observation], bool]:
    """Read the exact CSV bytes referenced by the manifest and normalize their timestamps."""
    readings = pd.read_csv(BytesIO(payload), usecols=[timestamp_column, target_column])
    observations = []
    has_timezone = None
    for line, (timestamp, reading) in enumerate(
        readings[[timestamp_column, target_column]].itertuples(index=False, name=None), start=2,
    ):
        try:
            at = datetime.fromisoformat(timestamp)
            value = None if pd.isna(reading) else float(reading)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{source}:{line}: expected an ISO timestamp and a numeric or empty reading.") from error
        aware = at.utcoffset() is not None
        if has_timezone is not None and aware != has_timezone:
            raise ValueError(f"{source}:{line}: timestamps must consistently include or omit a timezone.")
        has_timezone = aware
        # The engine needs comparable instants; naive source clocks retain their wall time in the export.
        normalized = at.astimezone(timezone.utc) if aware else at.replace(tzinfo=timezone.utc)
        observations.append(Observation(normalized, value))
    return observations, bool(has_timezone)


def run_replay_stage(dataset_dir: Path, output_dir: Path) -> None:
    replay_config = read_json_config("boiler_replay.json", dict)
    relative_input = Path(replay_config["input"])
    if relative_input.anchor or ".." in relative_input.parts:
        raise ValueError("The replay input must be a path within the dataset folder.")
    source = dataset_dir / relative_input
    payload = source.read_bytes()
    target = build_feature_selection(read_json_config("boiler_family_reduction.json", list))["target_column"]
    preprocessing = read_json_config("boiler_preprocessing.json", dict)
    timestamp = preprocessing["resampling_policy"]["timestamp_column"]
    log_step("Loading derived boiler observations for replay.")
    observations, has_timezone = read_observations(source, payload, timestamp, target)

    protocol = Protocol(
        step_seconds=replay_config["sampling_interval_seconds"],
        horizon_seconds=replay_config["forecast_horizon_seconds"],
    )
    grid = regular_grid(observations, protocol.step_seconds)
    # The boiler stage measures error and coverage using the persistence baseline.
    forecasts, decisions = replay(grid, protocol, threshold_c=None)

    errors = [row.abs_error_c for row in decisions if row.abs_error_c is not None]
    possible_pairs = max(0, len(grid) - protocol.horizon_seconds // protocol.step_seconds)
    coverage = len(errors) / possible_pairs if possible_pairs else None
    mae_c = mean(errors) if errors else None

    manifest = {
        "stage": REPLAY_STAGE_NAME,
        "model": "persistence",
        "dataset": dataset_dir.name,
        "input": relative_input.as_posix(),
        "input_sha256": sha256(payload).hexdigest(),
        "target_column": target,
        "timestamp_column": timestamp,
        "timestamp_basis": "UTC" if has_timezone else "source wall time (timezone unspecified)",
        "sampling_interval_seconds": protocol.step_seconds,
        "forecast_horizon_seconds": protocol.horizon_seconds,
        "value_unit": "degC",
        "scored_pairs": len(errors),
        "possible_pairs": possible_pairs,
        "coverage": coverage,
        "mae_c": mae_c,
    }
    log_step("Writing the replay trace, report and manifest.")
    write_boiler_replay(output_dir, forecasts, decisions, manifest, has_timezone)
