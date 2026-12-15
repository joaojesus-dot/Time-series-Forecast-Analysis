from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

import pandas as pd


class FeatureSelection(TypedDict):
    target_column: str
    candidate_a_features: list[str]
    candidate_b_features: list[str]
    candidate_c_features: list[str]


def build_boiler_quality_summary(folder: Path) -> dict[str, Any]:
    raw_path = folder / "data.csv"
    repaired_source_path = folder / "data_AutoReg.csv"

    raw_frame = pd.read_csv(raw_path)
    repaired_source_frame = pd.read_csv(repaired_source_path)

    timestamps = pd.to_datetime(raw_frame["date"], errors="coerce")
    gap_counts = timestamps.diff().dropna().dt.total_seconds().value_counts().sort_index()
    missing_by_column = raw_frame.isna().sum()
    changed_cells = (raw_frame.ne(repaired_source_frame) & ~(raw_frame.isna() & repaired_source_frame.isna())).sum().sum()

    return {
        "sources": [raw_path.name, repaired_source_path.name],
        "rows": len(raw_frame),
        "timestamp_column": "date",
        "time_range_start": timestamps.min(),
        "time_range_end": timestamps.max(),
        "timestamp_parse_failures": int(timestamps.isna().sum()),
        "duplicate_timestamps": int(timestamps.duplicated().sum()),
        "gap_counts": gap_counts.to_dict(),
        "missing_cells": int(missing_by_column.sum()),
        "missing_by_column": {column: int(count) for column, count in missing_by_column[missing_by_column.gt(0)].items()},
        "changed_cells": int(changed_cells),
    }


def analyze_boiler(folder: Path) -> str:
    summary = build_boiler_quality_summary(folder)
    gap_counts: dict[float, int] = dict(summary["gap_counts"])
    sources = list(summary["sources"])
    missing_by_column: dict[str, int] = dict(summary["missing_by_column"])

    boiler_quality_markdown = "\n".join(
        [
            "# Chinese Boiler Dataset",
            "",
            f"- Sources: `{ '`, `'.join(sources) }`",
            f"- Rows: {int(summary['rows']):,}",
            f"- Timestamp column: `{summary['timestamp_column']}`",
            f"- Time range: `{summary['time_range_start']}` to `{summary['time_range_end']}`",
            f"- Timestamp parse failures: {int(summary['timestamp_parse_failures'])}",
            f"- Duplicate timestamps: {int(summary['duplicate_timestamps'])}",
            f"- Unique timestamp gaps: {len(gap_counts)}",
            f"- Timestamp gap distribution: {', '.join(f'{int(gap)}s x {int(count)}' for gap, count in gap_counts.items())}",
            f"- Missing cells in `data.csv`: {int(summary['missing_cells'])}",
            f"- Missing detail: {', '.join(f'`{column}`: {int(count)}' for column, count in missing_by_column.items()) or 'none'}",
            f"- Cells changed by `data_AutoReg.csv`: {int(summary['changed_cells'])}",
            "",
            "## Notes",
            "- The raw dataset has a constant 5-second cadence across the full range.",
            "- The only missing values are 30 gaps in `YJJWSLL.AV_0#`.",
            "- `data_AutoReg.csv` only repairs those gaps and preserves the rest of the schema, so it is a natural source for the repaired working dataset.",
        ]
    )
    return boiler_quality_markdown


DATASET_ANALYZERS = {"chinese_boiler_dataset": analyze_boiler}


# ---------------------------------------------------------------------------
# Boiler data preparation
# ---------------------------------------------------------------------------
# The boiler source provides a raw file and an AutoReg-repaired file. We keep
# this repair step explicit because all later KDD artifacts must be traceable to
# the same cleaned working frame.

def load_repaired_boiler_frame(data_folder: Path) -> pd.DataFrame:
    raw = pd.read_csv(data_folder / "data.csv")
    autoreg = pd.read_csv(data_folder / "data_AutoReg.csv")
    # Align repairs by the reading time. Index alignment can fill a row with a different instant.
    raw = raw.set_index("date")
    autoreg = autoreg.set_index("date")
    if raw.index.hasnans or autoreg.index.hasnans or not raw.index.is_unique or not autoreg.index.is_unique:
        raise ValueError("Boiler source timestamps must be present and unique for timestamp-aligned repair.")
    if not raw.index.difference(autoreg.index).empty or not autoreg.index.difference(raw.index).empty:
        raise ValueError("Raw and AutoReg boiler data must contain the same timestamps.")
    if set(raw.columns) != set(autoreg.columns):
        raise ValueError("Raw and AutoReg boiler data must contain the same sensor columns.")
    return raw.fillna(autoreg).reset_index()


def build_feature_subset(
    dataset: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    timestamp_column: str = "date",
) -> pd.DataFrame:
    return dataset[[timestamp_column, target_column, *feature_columns]].copy()


def build_feature_selection(family_reduction_rows: list[dict[str, Any]]) -> FeatureSelection:
    """Derive forecasting subsets from the family-reduction config."""
    target_column = find_target_column(family_reduction_rows)
    return {
        "target_column": target_column,
        "candidate_a_features": variables_for_candidate(family_reduction_rows, "A", target_column),
        "candidate_b_features": variables_for_candidate(family_reduction_rows, "B", target_column),
        "candidate_c_features": variables_for_candidate(family_reduction_rows, "C", target_column),
    }


def find_target_column(family_reduction_rows: list[dict[str, Any]]) -> str:
    """Read the single target variable marked in the family-reduction config."""
    for row in family_reduction_rows:
        for representative in row.get("representative_variables", []):
            if representative.get("role") == "target":
                return str(representative["name"])
    raise ValueError("No target representative found in family reduction config.")


def variables_for_candidate(
    family_reduction_rows: list[dict[str, Any]],
    candidate: str,
    target_column: str,
) -> list[str]:
    """Return non-target representative variables assigned to one candidate set."""
    variables = []
    for row in family_reduction_rows:
        for representative in row.get("representative_variables", []):
            name = str(representative["name"])
            if name == target_column:
                continue
            if candidate in representative.get("candidates", []):
                variables.append(name)
    return variables
