from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .helpers import *  # noqa: F403

# Stage 3 final univariate comparison report helpers.

def build_best_univariate_r2_comparison(
    mlp_metrics: pd.DataFrame,
    lstm_metrics: pd.DataFrame,
    arima_metrics: pd.DataFrame,
    exponential_smoothing_metrics: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    rows.extend(best_r2_rows_for_family(mlp_metrics, "MLP", "model", "model_variant"))
    rows.extend(best_r2_rows_for_family(lstm_metrics, "LSTM", "model", "model_variant"))
    if not arima_metrics.empty:
        arima = arima_metrics[~arima_metrics["model"].astype(str).str.startswith("Persistence")].copy()
        rows.extend(best_r2_rows_for_family(arima, "ARIMA", "model", "model"))
    if not exponential_smoothing_metrics.empty:
        ets = exponential_smoothing_metrics.copy()
        if "smoothing_model_family" in ets.columns:
            ets = ets[~ets["smoothing_model_family"].astype(str).eq("persistence")].copy()
        rows.extend(best_r2_rows_for_family(ets, "ETS", "model", "model"))
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["granularity", "r2"], ascending=[True, False]).reset_index(drop=True)

def best_r2_rows_for_family(
    metrics: pd.DataFrame,
    model_family: str,
    model_column: str,
    configuration_column: str,
) -> list[dict[str, Any]]:
    if metrics.empty or "r2" not in metrics.columns or "granularity" not in metrics.columns:
        return []
    scored = metrics[pd.to_numeric(metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        return []
    best = (
        scored.sort_values(["granularity", "r2"], ascending=[True, False])
        .groupby("granularity", as_index=False)
        .head(1)
    )
    rows = []
    for row in best.to_dict("records"):
        rows.append(
            {
                "granularity": row.get("granularity"),
                "model_family": model_family,
                "model": row.get(model_column, ""),
                "configuration": row.get(configuration_column, ""),
                "r2": row.get("r2"),
                "runtime_seconds": row.get("training_seconds", row.get("fit_seconds")),
            }
        )
    return rows
