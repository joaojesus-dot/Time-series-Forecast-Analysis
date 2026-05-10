from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from preprocessing import FeatureSelection
except ImportError:  # pragma: no cover - package import path
    from ..preprocessing import FeatureSelection

# Shared markdown/table helpers used by report modules.

def match_selected_candidate_rows(
    mlp_test_comparison: pd.DataFrame,
    selected_config: list[dict[str, Any]],
) -> pd.DataFrame:
    rows = []
    for selected in selected_config:
        mask = (
            (mlp_test_comparison["granularity"] == selected["granularity"])
            & (mlp_test_comparison["difference_order"].astype(int) == int(selected["difference_order"]))
            & (mlp_test_comparison["training_smoothing_window"] == selected["training_smoothing_window"])
        )
        if "learning_rate_init" in selected:
            mask = mask & (
                mlp_test_comparison["learning_rate_init"].astype(float) == float(selected["learning_rate_init"])
            )
        matched = mlp_test_comparison[mask].copy()
        if matched.empty:
            rows.append({**selected, "candidate_label": "", "mae": float("nan"), "rmse": float("nan"), "r2": float("nan")})
            continue
        row = matched.sort_values(["mae", "rmse"]).iloc[0].to_dict()
        row["role"] = selected.get("role", "")
        rows.append(row)
    return pd.DataFrame(rows)

def summarize_metric_group(
    frame: pd.DataFrame,
    group_columns: list[str],
    metric_columns: list[str],
) -> pd.DataFrame:
    grouped = frame.groupby(group_columns, as_index=False)[metric_columns].mean()
    return grouped.rename(columns={metric: f"mean_{metric}" for metric in metric_columns})

def dataframe_to_markdown(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "_No rows available._"
    available_columns = [column for column in columns if column in frame.columns]
    if not available_columns:
        return "_No matching columns available._"
    lines = [
        "| " + " | ".join(title_case_column(column) for column in available_columns) + " |",
        "|" + "|".join(["---"] * len(available_columns)) + "|",
    ]
    for row in frame[available_columns].to_dict("records"):
        values = [format_markdown_value(row[column]) for column in available_columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)

def flatten_config_to_markdown_table(config: dict[str, Any]) -> str:
    rows = []
    for key, value in flatten_config_dict("", config):
        rows.append({"key": key, "value": value})
    if not rows:
        return "_No configuration values available._"
    return dataframe_to_markdown(pd.DataFrame(rows), ["key", "value"])

def flatten_config_dict(prefix: str, value: Any) -> list[tuple[str, str]]:
    if isinstance(value, dict):
        rows: list[tuple[str, str]] = []
        for key, item in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(flatten_config_dict(next_prefix, item))
        return rows
    if isinstance(value, list):
        return [(prefix, json.dumps(value))]
    return [(prefix, str(value))]

def format_markdown_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        if value != 0 and abs(value) < 0.001:
            return f"{value:.4g}"
        return f"{value:.3f}"
    return str(value).replace("\n", " ").replace("|", "/")

def title_case_column(column: str) -> str:
    return column.replace("_", " ").title()


__all__ = [
    "match_selected_candidate_rows",
    "summarize_metric_group",
    "dataframe_to_markdown",
    "flatten_config_to_markdown_table",
    "flatten_config_dict",
    "format_markdown_value",
    "title_case_column",
    "json",
    "Path",
    "Any",
    "pd",
    "FeatureSelection",
]
