"""Shared rendering utilities for plot stages."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def _downsample_by_step(frame: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if len(frame.index) <= max_points:
        return frame
    stride = max(1, len(frame.index) // max_points)
    sampled = frame.iloc[::stride].copy()
    if sampled.iloc[-1]["step"] != frame.iloc[-1]["step"]:
        sampled = pd.concat([sampled, frame.tail(1)], ignore_index=True)
    return sampled

def _safe_filename(value: str) -> str:
    return (
        value.replace("/", "-")
        .replace("\\", "-")
        .replace(":", "-")
        .replace(" ", "_")
        .replace("=", "_")
    )

def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Tight layout not applied.*", category=UserWarning)
        fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def first_forecast_output_scale(*frames: pd.DataFrame) -> str:
    for frame in frames:
        if "forecast_output_scale" not in frame.columns:
            continue
        values = frame["forecast_output_scale"].dropna()
        if not values.empty:
            return str(values.iloc[0])
    return "original"


def read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if "ds" in frame.columns:
        frame["ds"] = pd.to_datetime(frame["ds"], errors="coerce")
    return frame
