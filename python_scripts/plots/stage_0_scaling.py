"""Train/test panels used to compare MinMax and z-score scaling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .helpers import _save_figure


def _normalise_scaler_name(value: Any) -> str:
    """Normalise scaler labels used in plot specs."""
    text = str(value).strip().lower()
    if text in {"minmax", "min-max", "min_max", "min max"}:
        return "minmax"
    if text in {"standard", "standardscaler", "standard_scaler", "zscore", "z-score", "z_score"}:
        return "zscore"
    return text


def _scaling_record_map(records: list[dict[str, Any]], transform: str) -> dict[str, dict[str, Any]]:
    mapped: dict[str, dict[str, Any]] = {}
    for record in records:
        if str(record.get("transform")) != transform:
            continue
        mapped[_normalise_scaler_name(record.get("scaling_method"))] = record
    return mapped


def _series_from_scaling_record(record: dict[str, Any]) -> tuple[pd.Series, pd.Series]:
    dates = pd.to_datetime(pd.Series(record.get("dates", [])), errors="coerce").reset_index(drop=True)
    values = pd.to_numeric(pd.Series(record.get("values", [])), errors="coerce").reset_index(drop=True)
    valid = dates.notna() & values.notna()
    return dates[valid].reset_index(drop=True), values[valid].reset_index(drop=True)


def write_target_scaling_plots(spec: dict[str, Any]) -> None:
    """
    Stage 0 scaling decision plot.

    The plot is designed to support the scaler decision with test-period evidence:
      1. MinMax is fitted on train and can exceed [0, 1] in test.
      2. The zoom is centred on the strongest MinMax out-of-range point.
      3. MinMax compresses differenced signals more strongly than z-score.
    """
    output_dir = Path(spec["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    scaling_series = list(spec.get("scaling_series", []))
    train_fraction = float(spec.get("train_fraction", spec.get("train_ratio", 0.8)))
    train_fraction = min(max(train_fraction, 0.1), 0.95)

    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for item in scaling_series:
        by_dataset.setdefault(str(item.get("id_key", "dataset")), []).append(item)

    for id_key, records in by_dataset.items():
        # Compare the scalers for both the target level and its change from one reading to the next.
        level = _scaling_record_map(records, "scaled_level")
        d1 = _scaling_record_map(records, "scaled_first_difference")

        minmax_level = level.get("minmax")
        zscore_level = level.get("zscore")
        minmax_d1 = d1.get("minmax")
        zscore_d1 = d1.get("zscore")

        if minmax_level is None or zscore_level is None:
            continue

        mm_dates, mm_values = _series_from_scaling_record(minmax_level)
        _, zs_values = _series_from_scaling_record(zscore_level)
        if mm_values.empty or zs_values.empty:
            continue

        # Filter both scaler series together so the panels use the same positions and timestamps.
        valid = mm_dates.notna() & mm_values.notna() & zs_values.notna()
        mm_dates = mm_dates[valid].reset_index(drop=True)
        mm_values = mm_values[valid].reset_index(drop=True)
        zs_values = zs_values[valid].reset_index(drop=True)

        if len(mm_values) < 20:
            continue

        split_idx = int(len(mm_values) * train_fraction)
        split_idx = max(1, min(split_idx, len(mm_values) - 1))

        mm_test = mm_values.iloc[split_idx:]
        mm_test_dates = mm_dates.iloc[split_idx:]
        outside_mask = (mm_test > 1.0) | (mm_test < 0.0)

        outside_pct = float(outside_mask.mean() * 100.0) if len(outside_mask) else 0.0
        mm_test_max = float(mm_test.max()) if not mm_test.empty else np.nan
        mm_test_min = float(mm_test.min()) if not mm_test.empty else np.nan

        # Centre the zoom on the strongest out-of-range point. If there is no
        # out-of-range point, use the maximum MinMax value in the test set.
        if outside_mask.any():
            distance_from_range = pd.Series(
                np.where(
                    mm_test > 1.0,
                    mm_test - 1.0,
                    np.where(mm_test < 0.0, -mm_test, 0.0),
                ),
                index=mm_test.index,
            )
            peak_idx = int(distance_from_range.idxmax())
            zoom_title = "Test zoom around MinMax out-of-range peak"
        else:
            peak_idx = int(mm_test.idxmax())
            zoom_title = "Test zoom around maximum MinMax value"

        zoom_half_window = int(spec.get("scaling_zoom_half_window", 180))
        zoom_half_window = max(60, zoom_half_window)
        start_idx = max(0, peak_idx - zoom_half_window)
        end_idx = min(len(mm_values), peak_idx + zoom_half_window + 1)

        mm_zoom_dates = mm_dates.iloc[start_idx:end_idx]
        mm_zoom = mm_values.iloc[start_idx:end_idx]
        zs_zoom = zs_values.iloc[start_idx:end_idx]
        zoom_outside_mask = ((mm_zoom > 1.0) | (mm_zoom < 0.0)).reset_index(drop=True)

        fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
        axes = axes.ravel()

        # Panel 1: Full MinMax signal with train/test boundary.
        axes[0].plot(
            mm_dates,
            mm_values,
            linewidth=0.8,
            color="#4c72b0",
            label="MinMax scaled target",
        )
        axes[0].axhline(
            1.0,
            color="#c44e52",
            linestyle="--",
            linewidth=1.1,
            label="train upper bound = 1",
        )
        axes[0].axhline(
            0.0,
            color="#777777",
            linestyle=":",
            linewidth=0.9,
            label="train lower bound = 0",
        )
        axes[0].axvline(
            mm_dates.iloc[split_idx],
            color="#222222",
            linestyle=":",
            linewidth=1.0,
            label="test start",
        )
        axes[0].axvline(
            mm_dates.iloc[peak_idx],
            color="#555555",
            linestyle="-.",
            linewidth=0.9,
            label="zoom centre",
        )

        if outside_mask.any():
            axes[0].scatter(
                mm_test_dates[outside_mask],
                mm_test[outside_mask],
                s=18,
                color="#dd8452",
                label="test outside [0, 1]",
                zorder=3,
            )

        axes[0].set(title=f"MinMax in test: {outside_pct:.2f}% outside [0, 1]", xlabel="date", ylabel="scaled target")
        axes[0].legend(loc="best", fontsize=8)

        # Panel 2: Test zoom centred on the problematic point.
        ax_left = axes[1]
        ax_right = ax_left.twinx()

        ax_left.plot(
            mm_zoom_dates,
            mm_zoom,
            linewidth=1.0,
            color="#4c72b0",
            label="MinMax in test",
        )
        ax_left.axhline(
            1.0,
            color="#c44e52",
            linestyle="--",
            linewidth=1.0,
            label="MinMax upper bound = 1",
        )
        ax_left.axhline(
            0.0,
            color="#777777",
            linestyle=":",
            linewidth=0.9,
            label="MinMax lower bound = 0",
        )

        if zoom_outside_mask.any():
            ax_left.scatter(
                mm_zoom_dates.reset_index(drop=True)[zoom_outside_mask],
                mm_zoom.reset_index(drop=True)[zoom_outside_mask],
                s=24,
                color="#dd8452",
                label="MinMax outside [0, 1]",
                zorder=4,
            )

        ax_right.plot(
            mm_zoom_dates,
            zs_zoom,
            linewidth=0.9,
            color="#dd8452",
            alpha=0.75,
            label="z-score in test",
        )
        ax_right.axhline(0.0, color="#dd8452", linestyle=":", linewidth=0.8)

        ax_left.set(title=f"{zoom_title}: MinMax min={mm_test_min:.3f}, max={mm_test_max:.3f}", xlabel="date", ylabel="MinMax")
        ax_right.set_ylabel("z-score")

        left_lines, left_labels = ax_left.get_legend_handles_labels()
        right_lines, right_labels = ax_right.get_legend_handles_labels()
        ax_left.legend(left_lines + right_lines, left_labels + right_labels, loc="best", fontsize=8)

        # Panel 3 and 4: Differenced signal compression.
        if minmax_d1 is not None and zscore_d1 is not None:
            _, mm_d1_values = _series_from_scaling_record(minmax_d1)
            _, zs_d1_values = _series_from_scaling_record(zscore_d1)

            d1_split = int(len(mm_d1_values) * train_fraction)
            d1_split = max(1, min(d1_split, len(mm_d1_values) - 1)) if len(mm_d1_values) > 1 else 0

            mm_d1_test = mm_d1_values.iloc[d1_split:].dropna()
            zs_d1_test = zs_d1_values.iloc[d1_split:].dropna()

            axes[2].hist(
                mm_d1_test,
                bins=70,
                alpha=0.65,
                color="#4c72b0",
                label=f"MinMax d1 | std={mm_d1_test.std():.4f}",
            )
            axes[2].hist(
                zs_d1_test,
                bins=70,
                alpha=0.45,
                color="#dd8452",
                label=f"z-score d1 | std={zs_d1_test.std():.4f}",
            )
            axes[2].set(title="First difference in test: MinMax compresses the signal", xlabel="scaled first difference", ylabel="frequency")
            axes[2].legend(loc="best", fontsize=8)

            decision = pd.DataFrame(
                {
                    "scaler": ["MinMax", "z-score"],
                    "test_d1_std": [mm_d1_test.std(), zs_d1_test.std()],
                }
            )
            sns.barplot(data=decision, x="scaler", y="test_d1_std", ax=axes[3], color="#4c72b0")
            axes[3].set(title="Useful variation preserved in test first difference", xlabel="scaler", ylabel="standard deviation")

            if mm_d1_test.std() and np.isfinite(mm_d1_test.std()) and np.isfinite(zs_d1_test.std()):
                ratio = zs_d1_test.std() / mm_d1_test.std()
                axes[3].text(
                    0.5,
                    float(decision["test_d1_std"].max()) * 0.93,
                    f"z-score preserves ≈{ratio:.1f}x more variation",
                    ha="center",
                    fontsize=10,
                )
        else:
            axes[2].text(
                0.5,
                0.5,
                "No differenced series available in plot spec",
                ha="center",
                va="center",
            )
            axes[2].set_axis_off()
            axes[3].set_axis_off()

        fig.suptitle(
            f"{id_key} - Scaling decision: z-score vs MinMax",
            fontsize=14,
            fontweight="bold",
        )
        fig.tight_layout()

        # Keep the previous filename convention so existing slide links still work.
        _save_figure(fig, output_dir / f"{id_key}_scaling_decision.png")
