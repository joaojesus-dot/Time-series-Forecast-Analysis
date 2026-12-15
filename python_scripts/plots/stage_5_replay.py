"""Render the Stage 5 figures from saved replay artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..replay.artifacts import read_replay_csv

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def render_boiler(directory: Path) -> Path:
    """Plot the persistence trace and absolute errors from the boiler replay."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    rows = read_replay_csv(directory / "replay.csv")
    if not rows:
        raise ValueError(f"No boiler readings to plot in {directory / 'replay.csv'}")
    times = [datetime.fromisoformat(row["target_at"]) for row in rows]
    horizon_minutes = manifest["forecast_horizon_seconds"] / 60
    figure, (trace_axis, error_axis) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, layout="constrained",
    )
    figure.suptitle(f"Boiler replay: {horizon_minutes:g}-minute persistence")
    trace_axis.plot(times, plot_values(rows, "observed_c"), label="Observed", linewidth=1.0, color="#163d5c")
    trace_axis.plot(times, plot_values(rows, "forecast_c"), label="Persistence", linewidth=0.8, color="#009a96")
    trace_axis.set_ylabel("Temperature (deg C)")
    trace_axis.legend(loc="best")
    error_axis.plot(times, plot_values(rows, "abs_error_c"), linewidth=0.8, color="#163d5c")
    error_axis.set_ylabel("Absolute error (deg C)")
    error_axis.set_xlabel(manifest["timestamp_basis"])
    if manifest["mae_c"] is not None:
        mae = manifest["mae_c"]
        error_axis.axhline(mae, color="#bf3d32", linestyle="--", label=f"MAE {mae:.3f} deg C")
        error_axis.legend(loc="best")
    date_locator = mdates.AutoDateLocator()
    error_axis.xaxis.set_major_locator(date_locator)
    error_axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(date_locator))
    for axis in (trace_axis, error_axis):
        axis.grid(axis="y", alpha=0.2)
    return save_replay_figure(figure, directory / "boiler_replay.png", dpi=150)


def render_demo(directory: Path) -> Path:
    """Plot the synthetic observations, forecasts and residual alerts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    start = datetime.fromisoformat(metrics["protocol"]["validation_end"])
    rows = read_test_window(directory / "replay.csv", start)
    dates = [datetime.fromisoformat(row["target_at"]) for row in rows]
    delays = metrics["detection_delays_seconds"]
    delay_text = f"{delays[0]:.0f} s" if delays else "not detected"

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]}, layout="constrained",
    )
    fig.suptitle("Three-minute sensor replay | fictional data", fontsize=17, fontweight="bold")
    top.set_title(
        f"Persistence MAE {metrics['test_mae_c']:.3f} °C   ·   "
        f"Events {metrics['events_detected']}/{metrics['events_total']}   ·   "
        f"Delay {delay_text}   ·   False alert episodes {metrics['false_alert_episodes']}",
        fontsize=11,
    )
    top.plot(dates, plot_values(rows, "observed_c"), color="#163d5c", label="Observed", linewidth=1.8)
    top.plot(dates, plot_values(rows, "forecast_c"), color="#009a96", label="Issued 3 min earlier", linewidth=1.5)
    alerts = [index for index, row in enumerate(rows) if row["alert"] == "True"]
    top.scatter(
        [dates[index] for index in alerts], plot_values([rows[index] for index in alerts], "observed_c"),
        color="#bf3d32", marker="v", s=32, label="2-of-3 alert", zorder=5,
    )
    bottom.plot(dates, plot_values(rows, "abs_error_c"), color="#163d5c", linewidth=1.5, label="Absolute error")
    bottom.axhline(metrics["threshold_c"], color="#bf3d32", linestyle="--", label="Validation threshold")

    events = read_replay_csv(directory / "events.csv")
    sample_step = timedelta(seconds=metrics["protocol"]["step_seconds"])
    for axis in (top, bottom):
        for event in events:
            axis.axvspan(
                datetime.fromisoformat(event["start_at"]), datetime.fromisoformat(event["end_at"]),
                color="#f2cd75", alpha=0.3,
            )
        for row, date in zip(rows, dates):
            if row["status"] in ("missing_observation", "missing_forecast"):
                axis.axvspan(date, date + sample_step, color="#bac3cd", alpha=0.4, linewidth=0)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    top.set_ylabel("Temperature (°C)")
    bottom.set_ylabel("Absolute error (°C)")
    bottom.set_xlabel("1 January 2026 · UTC · 30-second readings")
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=start.tzinfo))
    top.legend(loc="upper right", frameon=False, ncols=3, fontsize=9)
    handles, labels = bottom.get_legend_handles_labels()
    handles.extend([Patch(facecolor="#f2cd75", alpha=0.5), Patch(facecolor="#bac3cd", alpha=0.6)])
    bottom.legend(
        handles, labels + ["Injected event", "Insufficient data"],
        loc="upper right", frameon=False, ncols=2, fontsize=9,
    )
    fig.text(
        0.01, -0.035,
        "One constructed episode; no real-world failure or advance-risk performance is claimed. "
        "Recovery produces a false alert. Missing data reset the detector.",
        fontsize=9, color="#475569",
    )
    return save_replay_figure(fig, directory / "replay.png", dpi=160)


def render_comparison(directory: Path) -> list[Path]:
    """Plot paired test metrics and each model's independent forecast trace."""
    import matplotlib

    matplotlib.use("Agg")
    data = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    return [
        write_comparison_overview(data["rows"], data["support"], directory / "comparison.png"),
        write_comparison_forecasts(data["rows"], directory),
    ]


def write_comparison_overview(
    rows: list[dict[str, Any]], support: dict[str, int], output: Path,
) -> Path:
    import matplotlib.pyplot as plt

    names = [row["model"] for row in rows]
    colors = ["#008d8b" if name == "persistence" else "#284e70" for name in names]
    positions = list(range(len(rows)))
    mae = [row["paired_test_mae_c"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    error_axis, alert_axis = axes

    error_axis.barh(positions, mae, color=colors)
    error_axis.set_yticks(positions, names)
    error_axis.invert_yaxis()
    error_axis.set_xlabel("MAE (°C) · lower is better")
    error_axis.set_title(f"Identical {support['paired_forecast_targets']} test targets")
    error_axis.axvline(mae[0], color="#008d8b", linestyle="--", linewidth=1)
    for position, value in enumerate(mae):
        error_axis.text(value + 0.02, position, f"{value:.3f}", va="center", fontsize=9)
    error_axis.set_xlim(0, max(mae) * 1.17)

    alert_axis.barh(positions, [row["common_normal_alert_minutes"] for row in rows], color=colors)
    alert_axis.set_yticks(positions, names)
    alert_axis.invert_yaxis()
    alert_axis.set_xlabel("Minutes alerting in normal periods · lower is better")
    alert_axis.set_title(f"Identical {support['common_detector_slots']} decision slots")

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", alpha=0.15)
    fig.suptitle("Historical model families on CPU | fictional sensor replay", fontsize=15, fontweight="bold")
    fig.text(
        0.02, -0.04, "One constructed event; differences do not establish real-world failure performance.",
        fontsize=10, color="#475569",
    )
    return save_replay_figure(fig, output, dpi=160)


def write_comparison_forecasts(rows: list[dict[str, Any]], directory: Path) -> Path:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    # These settings are recorded in the existing ledgers and apply to the shared fixture.
    metrics = json.loads((directory / "persistence" / "metrics.json").read_text(encoding="utf-8"))
    start = datetime.fromisoformat(metrics["protocol"]["validation_end"])
    events = read_replay_csv(directory / "events.csv")
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, sharey=True, layout="constrained")
    for axis, row in zip(axes.flat, rows):
        samples = read_test_window(directory / row["model"] / "replay.csv", start)
        dates = [datetime.fromisoformat(sample["target_at"]) for sample in samples]
        axis.plot(dates, plot_values(samples, "observed_c"), color="#163d5c", lw=1.4, label="Observed")
        axis.plot(dates, plot_values(samples, "forecast_c"), color="#009a96", lw=1, label="3-min forecast")
        alerts = [index for index, sample in enumerate(samples) if sample["alert"] == "True"]
        axis.scatter(
            [dates[index] for index in alerts], plot_values([samples[index] for index in alerts], "observed_c"),
            color="#b84335", s=10, marker="v", zorder=4,
        )
        for event in events:
            axis.axvspan(
                datetime.fromisoformat(event["start_at"]), datetime.fromisoformat(event["end_at"]),
                color="#f2cd75", alpha=0.25,
            )
        axis.set_title(row["model"])
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        axis.xaxis.set_major_locator(mdates.MinuteLocator(byminute=[30, 0]))
    for axis in list(axes.flat)[len(rows):]:
        axis.set_visible(False)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Observed readings and forecasts issued three minutes earlier | CPU", fontsize=16, fontweight="bold",
    )
    fig.supxlabel("1 January 2026 · UTC · red markers show residual alerts")
    fig.supylabel("Fictional temperature (°C)")
    return save_replay_figure(fig, directory / "replay_all_models.png", dpi=150)


def read_test_window(path: Path, start: datetime) -> list[dict[str, str]]:
    return [row for row in read_replay_csv(path) if datetime.fromisoformat(row["target_at"]) >= start]


def plot_values(rows: list[dict[str, str]], column: str) -> list[float]:
    return [float(row[column]) if row[column] else float("nan") for row in rows]


def save_replay_figure(figure: Figure, output: Path, dpi: int) -> Path:
    import matplotlib.pyplot as plt

    figure.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output
