"""Causal replay. Event annotations are used only by the offline evaluator.

The default forecast at t is the current reading, addressed to exactly t + 180 s.
The detector at t consumes the forecast already issued for t, then the engine
issues a new forecast. There is no interpolation, model refit, or network I/O.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from statistics import mean
from typing import Iterable


@dataclass(frozen=True)
class Observation:
    at: datetime
    value_c: float | None


@dataclass(frozen=True)
class Event:
    event_id: str
    start_at: datetime
    end_at: datetime  # exclusive
    description: str


@dataclass(frozen=True)
class Protocol:
    train_end: datetime = datetime(2026, 1, 1, 3, tzinfo=timezone.utc)
    validation_end: datetime = datetime(2026, 1, 1, 4, 30, tzinfo=timezone.utc)
    step_seconds: int = 30
    horizon_seconds: int = 180
    threshold_quantile: float = 0.995
    minimum_threshold_c: float = 0.5
    window_size: int = 3
    required_exceedances: int = 2

    def __post_init__(self) -> None:
        if self.step_seconds <= 0 or self.horizon_seconds <= 0:
            raise ValueError("Sampling interval and horizon must be positive.")
        if self.horizon_seconds % self.step_seconds:
            raise ValueError("Horizon must be an exact number of sampling intervals.")
        if not 0 < self.threshold_quantile <= 1 or self.minimum_threshold_c <= 0:
            raise ValueError("Invalid threshold policy.")
        if not 1 <= self.required_exceedances <= self.window_size:
            raise ValueError("Invalid persistence rule.")
        for boundary in (self.train_end, self.validation_end):
            if boundary.tzinfo is None or boundary.utcoffset() is None:
                raise ValueError("Split boundaries must include a timezone.")
        if self.train_end >= self.validation_end:
            raise ValueError("Training must finish before validation finishes.")


@dataclass(frozen=True)
class Forecast:
    issued_at: datetime
    target_at: datetime
    forecast_c: float


@dataclass(frozen=True)
class Decision:
    target_at: datetime
    issued_at: datetime | None
    observed_c: float | None
    forecast_c: float | None
    residual_c: float | None
    abs_error_c: float | None
    threshold_c: float | None
    exceeded: bool | None
    alert: bool | None
    status: str


def synthetic_sample(seed: int = 20261109) -> tuple[list[Observation], list[Event]]:
    """Six fictional hours; the formula and event schedule are fixed in advance.

    None of the parameters are estimated from boiler, AGV, or weather records.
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


def regular_grid(observations: Iterable[Observation], step_seconds: int) -> list[Observation]:
    """Insert explicit missing slots; reject duplicates and off-grid timestamps."""
    if step_seconds <= 0:
        raise ValueError("The sampling interval must be positive.")
    result: list[Observation] = []
    step = timedelta(seconds=step_seconds)
    for obs in observations:
        if obs.at.tzinfo is None or obs.at.utcoffset() is None:
            raise ValueError("Timestamps must include a timezone.")
        if obs.value_c is not None and not math.isfinite(obs.value_c):
            raise ValueError("Readings must be finite numbers or None.")
        if result:
            difference = (obs.at - result[-1].at).total_seconds()
            if difference <= 0 or difference % step_seconds:
                raise ValueError("Timestamps must increase on the sampling grid.")
            while result[-1].at + step < obs.at:
                result.append(Observation(result[-1].at + step, None))
        result.append(obs)
    if not result:
        raise ValueError("At least one observation is required.")
    return result


class ReplayEngine:
    """Stateful processing of one newly arrived observation at a time."""

    def __init__(self, protocol: Protocol, threshold_c: float,
                 issued_forecasts: dict[datetime, Forecast] | None = None):
        if not math.isfinite(threshold_c) or threshold_c <= 0:
            raise ValueError("The detector needs a positive finite threshold.")
        self.protocol = protocol
        self.threshold_c = threshold_c
        self.pending: dict[datetime, Forecast] = {}
        self.recent: deque[bool] = deque(maxlen=protocol.window_size)
        self.previous_at: datetime | None = None
        self.issued_forecasts = issued_forecasts

    def advance(self, obs: Observation) -> tuple[Forecast | None, Decision]:
        step = timedelta(seconds=self.protocol.step_seconds)
        if obs.at.tzinfo is None or obs.at.utcoffset() is None:
            raise ValueError("Timestamps must include a timezone.")
        if self.previous_at is not None and obs.at != self.previous_at + step:
            raise ValueError("Pass consecutive slots from regular_grid to the engine.")
        if obs.value_c is not None and not math.isfinite(obs.value_c):
            raise ValueError("Readings must be finite numbers or None.")
        self.previous_at = obs.at
        matured = self.pending.pop(obs.at, None)
        residual = (obs.value_c - matured.forecast_c
                    if obs.value_c is not None and matured is not None else None)
        enabled = obs.at >= self.protocol.validation_end
        exceeded = abs(residual) > self.threshold_c if enabled and residual is not None else None
        alert = None
        if obs.value_c is None:
            status = "missing_observation"
            self.recent.clear()
        elif matured is None:
            status = "missing_forecast"
            self.recent.clear()
        elif not enabled:
            status = "calibration_only"
            self.recent.clear()
        else:
            self.recent.append(bool(exceeded))
            status = "ok" if len(self.recent) == self.protocol.window_size else "warming_up"
            if status == "ok":
                alert = sum(self.recent) >= self.protocol.required_exceedances
        decision = Decision(
            obs.at, matured.issued_at if matured else None, obs.value_c,
            matured.forecast_c if matured else None, residual,
            abs(residual) if residual is not None else None,
            self.threshold_c if enabled else None, exceeded, alert, status,
        )
        forecast = None
        if obs.value_c is not None:
            forecast = (Forecast(obs.at, obs.at + timedelta(seconds=self.protocol.horizon_seconds), obs.value_c)
                        if self.issued_forecasts is None else self.issued_forecasts.get(obs.at))
            if forecast is not None:
                self.pending[forecast.target_at] = forecast
        return forecast, decision


def replay(observations: list[Observation], protocol: Protocol,
           threshold_c: float, issued_forecasts: dict[datetime, Forecast] | None = None
           ) -> tuple[list[Forecast], list[Decision]]:
    engine = ReplayEngine(protocol, threshold_c, issued_forecasts)
    forecasts, decisions = [], []
    for obs in observations:
        forecast, decision = engine.advance(obs)
        if forecast is not None:
            forecasts.append(forecast)
        decisions.append(decision)
    return forecasts, decisions


def within_block(decisions: list[Decision], start: datetime, end: datetime) -> list[Decision]:
    """Both forecast origin and target must be inside the same [start, end) block."""
    return [row for row in decisions if row.issued_at is not None
            and start <= row.issued_at and row.target_at < end
            and row.abs_error_c is not None]


def empirical_quantile(values: list[float], quantile: float) -> float:
    """Conservative nearest-rank empirical quantile; no test-dependent selection."""
    if not values:
        raise ValueError("No valid within-validation forecast errors for calibration.")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def alert_runs(decisions: list[Decision], step_seconds: int) -> list[list[Decision]]:
    runs: list[list[Decision]] = []
    current: list[Decision] = []
    for row in decisions:
        if current and row.target_at != current[-1].target_at + timedelta(seconds=step_seconds):
            runs.append(current)
            current = []
        if row.alert is True:
            current.append(row)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def event_metrics(decisions: list[Decision], events: list[Event],
                  protocol: Protocol) -> tuple[dict, list[dict]]:
    """Group contiguous alerts, rather than counting each alerting reading."""
    runs = alert_runs(decisions, protocol.step_seconds)
    truth_at = lambda at: any(event.start_at <= at < event.end_at for event in events)
    false_runs = [run for run in runs if not any(truth_at(row.target_at) for row in run)]
    valid = [row for row in decisions if row.alert is not None]
    normal = [row for row in valid if not truth_at(row.target_at)]
    normal_hours = len(normal) * protocol.step_seconds / 3600
    event_rows = []
    for event in events:
        matches = [row for row in decisions
                   if event.start_at <= row.target_at < event.end_at and row.alert is True]
        eligible = [row for row in valid if event.start_at <= row.target_at < event.end_at]
        event_rows.append({
            **asdict(event), "detected": bool(matches), "evaluable_slots": len(eligible),
            "expected_slots": int((event.end_at - event.start_at).total_seconds() / protocol.step_seconds),
            "first_alert_at": matches[0].target_at if matches else None,
            "detection_delay_seconds": (matches[0].target_at - event.start_at).total_seconds() if matches else None,
        })
    return {
        "events_total": len(events), "events_detected": sum(row["detected"] for row in event_rows),
        "alert_episodes": len(runs), "false_alert_episodes": len(false_runs),
        "normal_evaluable_hours": normal_hours,
        "false_alert_episodes_per_normal_hour": len(false_runs) / normal_hours if normal_hours else None,
        "detection_delays_seconds": [row["detection_delay_seconds"] for row in event_rows if row["detected"]],
        "detector_evaluable_slots": len(valid), "test_slots": len(decisions),
        "detector_coverage": len(valid) / len(decisions) if decisions else None,
    }, event_rows


def run_experiment(observations: Iterable[Observation], events: list[Event],
                   protocol: Protocol = Protocol(), *,
                   issued_forecasts: list[Forecast] | None = None,
                   model_name: str = "persistence") -> dict:
    grid = regular_grid(observations, protocol.step_seconds)
    end = grid[-1].at + timedelta(seconds=protocol.step_seconds)
    if not grid[0].at < protocol.train_end < protocol.validation_end < end:
        raise ValueError("The sample must cover training, validation, and test blocks.")
    for boundary in (protocol.train_end, protocol.validation_end):
        if (boundary - grid[0].at).total_seconds() % protocol.step_seconds:
            raise ValueError("Split boundaries must lie on the sampling grid.")
    if any(event.start_at >= event.end_at for event in events):
        raise ValueError("Event intervals must have positive duration.")
    ledger = None
    if issued_forecasts is not None:
        ledger = {}
        observed = {row.at: row.value_c for row in grid}
        for forecast in issued_forecasts:
            if forecast.issued_at in ledger:
                raise ValueError("Duplicate forecast issue time.")
            if forecast.target_at != forecast.issued_at + timedelta(seconds=protocol.horizon_seconds):
                raise ValueError("A forecast target does not match the protocol horizon.")
            if observed.get(forecast.issued_at) is None:
                raise ValueError("A forecast was issued without an available observation.")
            if not math.isfinite(forecast.forecast_c):
                raise ValueError("Forecast values must be finite.")
            ledger[forecast.issued_at] = forecast
    # The first pass only collects past-issued forecast residuals. No decision
    # from this pass is published or used to choose the detector rule.
    _, preliminary = replay(grid, protocol, protocol.minimum_threshold_c, ledger)
    calibration = within_block(preliminary, protocol.train_end, protocol.validation_end)
    errors = [row.abs_error_c for row in calibration if row.abs_error_c is not None]
    threshold = max(protocol.minimum_threshold_c, empirical_quantile(errors, protocol.threshold_quantile))
    forecasts, decisions = replay(grid, protocol, threshold, ledger)
    train = within_block(decisions, grid[0].at, protocol.train_end)
    test = within_block(decisions, protocol.validation_end, end)
    test_rows = [row for row in decisions if row.target_at >= protocol.validation_end]
    test_events = [event for event in events if protocol.validation_end <= event.start_at < end]
    detection, event_rows = event_metrics(test_rows, test_events, protocol)
    expected_test_origins = max(0, len(test_rows) - protocol.horizon_seconds // protocol.step_seconds)
    metrics = {
        "model": model_name, "data": "wholly_synthetic", "unit": "degrees_Celsius",
        "protocol": asdict(protocol), "threshold_c": threshold,
        "threshold_available_at": protocol.validation_end,
        "calibration_pairs": len(calibration),
        "training_mae_c": mean(row.abs_error_c for row in train) if train else None,
        "test_mae_c": mean(row.abs_error_c for row in test) if test else None,
        "test_forecast_pairs": len(test), "test_possible_within_block_pairs": expected_test_origins,
        "test_forecast_coverage": len(test) / expected_test_origins if expected_test_origins else None,
        "missing_observation_slots": sum(row.value_c is None for row in grid),
        "test_status_counts": {status: sum(row.status == status for row in test_rows)
                               for status in sorted({row.status for row in test_rows})},
        **detection,
        "limitations": [
            "One constructed episode; no estimate of real-world fault detection performance.",
            "Persistence adapts to the new level and can alert again on recovery.",
            "The 15-minute event-onset risk model is not implemented.",
            ("Historical ARIMA, ETS, MLP and LSTM experiments have not been rerun here."
             if model_name == "persistence" else
             "This CPU replay refits a historical model family on fictional data; it does not reproduce historical boiler results."),
        ],
    }
    return {"observations": grid, "events": events, "forecasts": forecasts,
            "decisions": decisions, "metrics": metrics, "event_scores": event_rows}
