from __future__ import annotations

import json
from typing import Any

import pandas as pd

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



def forecast_horizon_step_summary(horizon: str) -> str:
    if horizon == "1step":
        return "It is one row ahead at each granularity."
    try:
        horizon_seconds = pd.Timedelta(horizon).total_seconds()
    except ValueError:
        return "Forecast steps depend on each granularity's sampling cadence."
    cadence_seconds = {"raw": 5.0, "30s": 30.0, "1min": 60.0}
    step_parts = [
        f"{granularity}={int(horizon_seconds / cadence)}"
        for granularity, cadence in cadence_seconds.items()
        if horizon_seconds >= cadence and horizon_seconds % cadence == 0
    ]
    if not step_parts:
        return "Forecast steps depend on each granularity's sampling cadence."
    return f"At that horizon, forecast steps are: {', '.join(step_parts)}."

def forecasting_horizon_notes(horizon: str) -> list[str]:
    if horizon == "1step":
        return [
            "- A `1step` horizon is evaluated across the whole test split; it is one row ahead per timestamp, not a single forecast point.",
            "- Because row duration differs by granularity, raw, 30s, and 1min one-step metrics should not be treated as the same real-time horizon.",
        ]
    return [
        f"- This run uses a common real-time horizon: `{horizon}`.",
        f"- {forecast_horizon_step_summary(horizon)}",
    ]


def best_metric_rows(frame: pd.DataFrame, group_columns: list[str], metric: str) -> pd.DataFrame:
    ascending = metric != "r2"
    tie_columns = [column for column in ["rmse", "mae"] if column in frame.columns and column != metric]
    sort_columns = group_columns + [metric] + tie_columns
    sort_ascending = [True] * len(group_columns) + [ascending] + [True] * len(tie_columns)
    return frame.sort_values(sort_columns, ascending=sort_ascending).groupby(group_columns, as_index=False).head(1)


def format_grid_review_markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "_No rows available._"
    available = [column for column in columns if column in frame.columns]
    if not available:
        return "_No matching columns available._"
    lines = ["| " + " | ".join(available) + " |", "| " + " | ".join(["---"] * len(available)) + " |"]
    for row in frame[available].to_dict("records"):
        lines.append("| " + " | ".join(_format_markdown_value(row[column]) for column in available) + " |")
    return "\n".join(lines)


def _format_markdown_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def format_archived_markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows available._"
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{float(value):.3f}")
        else:
            display[column] = display[column].fillna("").astype(str)
    headers = [str(column).replace("_", " ").title() for column in display.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in display.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)
