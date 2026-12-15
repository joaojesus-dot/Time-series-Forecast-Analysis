"""Run the Stage 5 synthetic example with the standard library."""

from __future__ import annotations

import argparse
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..forecasting.artifacts import DEFAULT_REPLAY_OUTPUT
from .artifacts import write_synthetic_replay as write_results
from .core import Event, Observation, run_experiment


def synthetic_sample(seed: int = 20261109) -> tuple[list[Observation], list[Event]]:
    """Six fictional hours; the formula and event schedule are fixed in advance.

    The formula and event describe a fictional temperature signal.
    The injected step has no precursor, so this is a detection demonstration.
    """
    rng = random.Random(seed)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    observations = []
    for index in range(720):
        normal = (537.5 + 1.2 * math.sin(2 * math.pi * index / 180)
                  + 0.3 * math.sin(2 * math.pi * index / 41)
                  + rng.uniform(-0.12, 0.12))
        value = normal + (9.0 if 600 <= index < 630 else 0.0)
        observations.append(Observation(
            start + timedelta(seconds=30 * index),
            None if 672 <= index < 678 else round(value, 6),
        ))
    events = [Event("synthetic-step-01", observations[600].at, observations[630].at,
                    "Fictional +9 C step; no physical fault or advance warning implied.")]
    return observations, events


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline, standard-library CPU replay on fictional sensor data.")
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPLAY_OUTPUT / "synthetic_demo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    observations, events = synthetic_sample(args.seed)
    result = run_experiment(observations, events)
    write_results(result, args.output, args.seed)
    metrics = result["metrics"]
    print(f"Persistence MAE: {metrics['test_mae_c']:.6f} C | "
          f"events: {metrics['events_detected']}/{metrics['events_total']} | "
          f"false alert episodes: {metrics['false_alert_episodes']}")
    print(f"Artifacts: {args.output.resolve()}")


if __name__ == "__main__":
    main()
