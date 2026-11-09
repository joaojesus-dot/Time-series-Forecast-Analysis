"""Optional scientific figure: python -m industrial_replay.plot outputs/cpu_replay.

Requires requirements-plot.txt; the actual replay and tests use only stdlib.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path


def render(directory: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    start = datetime.fromisoformat(metrics["protocol"]["validation_end"].replace("Z", "+00:00"))
    with (directory / "replay.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if datetime.fromisoformat(row["target_at"]) >= start]
    dates = [datetime.fromisoformat(row["target_at"]) for row in rows]
    number = lambda value: float(value) if value else float("nan")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1]}, layout="constrained")
    fig.suptitle("Three-minute sensor replay | fictional data", fontsize=17, fontweight="bold")
    top.set_title(f"Persistence MAE {metrics['test_mae_c']:.3f} °C   ·   "
                  f"Events {metrics['events_detected']}/{metrics['events_total']}   ·   "
                  f"Delay {metrics['detection_delays_seconds'][0]:.0f} s   ·   "
                  f"False alert episodes {metrics['false_alert_episodes']}", fontsize=11)
    top.plot(dates, [number(row["observed_c"]) for row in rows], color="#163d5c", label="Observed", linewidth=1.8)
    top.plot(dates, [number(row["forecast_c"]) for row in rows], color="#009a96", label="Issued 3 min earlier", linewidth=1.5)
    alerts = [i for i, row in enumerate(rows) if row["alert"] == "True"]
    top.scatter([dates[i] for i in alerts], [number(rows[i]["observed_c"]) for i in alerts],
                color="#bf3d32", marker="v", s=32, label="2-of-3 alert", zorder=5)
    bottom.plot(dates, [number(row["abs_error_c"]) for row in rows], color="#163d5c", linewidth=1.5, label="Absolute error")
    bottom.axhline(metrics["threshold_c"], color="#bf3d32", linestyle="--", label="Validation threshold")
    with (directory / "events.csv").open(encoding="utf-8", newline="") as stream:
        events = list(csv.DictReader(stream))
    for ax in (top, bottom):
        for event in events:
            ax.axvspan(datetime.fromisoformat(event["start_at"]), datetime.fromisoformat(event["end_at"]),
                       color="#f2cd75", alpha=0.3)
        for row, date in zip(rows, dates):
            if row["status"] in ("missing_observation", "missing_forecast"):
                ax.axvspan(date, date + timedelta(seconds=30), color="#bac3cd", alpha=0.4, linewidth=0)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    top.set_ylabel("Temperature (°C)")
    bottom.set_ylabel("Absolute error (°C)")
    bottom.set_xlabel("1 January 2026 · UTC · 30-second readings")
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=start.tzinfo))
    top.legend(loc="upper right", frameon=False, ncols=3, fontsize=9)
    handles, labels = bottom.get_legend_handles_labels()
    handles.extend([Patch(facecolor="#f2cd75", alpha=0.5), Patch(facecolor="#bac3cd", alpha=0.6)])
    bottom.legend(handles, labels + ["Injected event", "Insufficient data"], loc="upper right", frameon=False, ncols=2, fontsize=9)
    fig.text(0.01, -0.035, "One constructed episode; no real-world failure or advance-risk performance is claimed. "
             "Recovery produces a false alert. Missing data reset the detector.", fontsize=9, color="#475569")
    output = directory / "replay.png"
    fig.savefig(output, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description="Render a completed CPU replay with Matplotlib.")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(render(args.directory).resolve())


if __name__ == "__main__":
    main()
