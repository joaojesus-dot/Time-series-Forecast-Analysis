"""Manage the output layout and local boiler experiment artifacts."""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from ..config import CONFIG_DIR

if TYPE_CHECKING:
    import pandas as pd

ARIMAX_BASELINE_FILENAME = "arimax_baseline.json"
REPLAY_STAGE_NAME = "stage_5_replay"
DEFAULT_REPLAY_OUTPUT = Path("outputs/chinese_boiler_dataset/current") / REPLAY_STAGE_NAME


def write_arimax_baseline(output_dir: Path, baseline: dict[str, Any], stage: str) -> dict[str, Any]:
    snapshot = {**baseline, "source": f"Forecasting configuration for {stage}"} if baseline else {}
    path = output_dir / ARIMAX_BASELINE_FILENAME
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)
    return snapshot


def read_arimax_baseline(output_dir: Path, configured_baseline: dict[str, Any]) -> dict[str, Any]:
    # Stage 4 plot refresh uses the baseline saved with the original ARIMAX run.
    path = output_dir / ARIMAX_BASELINE_FILENAME
    if not path.is_file():
        # Legacy outputs used the fixed configured reference without saving a snapshot.
        if not configured_baseline:
            return {}
        return {**configured_baseline, "source": "Current configuration (legacy run without a snapshot)"}
    baseline = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(baseline, dict):
        raise ValueError(f"{path}: expected a baseline object.")
    return baseline


def resolve_current_stage_output(
    current_output: Path, forecasting_config: dict[str, Any], skip_forecasting: bool,
) -> Path:
    """Return the stage directory inside the active output tree."""
    if skip_forecasting:
        return current_output / "stage_0_preprocessing"

    stage_name = str(forecasting_config.get("active_stage", "")).strip()
    layout_path = CONFIG_DIR / "artifact_layout.json"
    stage_dirs = json.loads(layout_path.read_text(encoding="utf-8"))
    if not isinstance(stage_dirs, dict):
        raise ValueError(f"{layout_path}: expected a mapping of stage names to directories.")
    if stage_name in stage_dirs:
        relative_directory = stage_dirs[stage_name]
        if not isinstance(relative_directory, str) or not relative_directory.strip():
            raise ValueError(f"{layout_path}: expected a directory for {stage_name!r}.")
        relative_path = Path(relative_directory)
        if relative_path.anchor or ".." in relative_path.parts or relative_path == Path("."):
            raise ValueError(f"{layout_path}: expected a path within the current tree for {stage_name!r}.")
        return current_output / relative_path

    fallback_root = "stage_4_multivariate_models" if stage_name.startswith("stage_4_") else "stage_3_advanced_models"
    return current_output / fallback_root / sanitize_run_tag(stage_name or "forecasting")


def is_model_specific_stage(forecasting_config: dict[str, Any]) -> bool:
    """Stage 3/4 folders already encode the model family, so artifacts do not need extra nesting."""
    stage_name = str(forecasting_config.get("active_stage", "")).strip()
    return stage_name.startswith("stage_3_univariate_") or stage_name.startswith("stage_4_")


def write_artifact_index(current_output: Path) -> None:
    """Copy the documented output tree into the current results directory."""
    current_output.mkdir(parents=True, exist_ok=True)
    index_text = (CONFIG_DIR / "artifact_index.md").read_text(encoding="utf-8")
    (current_output / "artifact_index.md").write_text(index_text, encoding="utf-8")


def migrate_pre_current_active_artifacts(dataset_output: Path) -> None:
    """Move the former flat active artifact tree aside once, keeping history untouched."""
    legacy_root = dataset_output / "legacy" / "pre_current_refactor"
    legacy_root.mkdir(parents=True, exist_ok=True)
    # Only the previous active folders are moved. `history/` is deliberately excluded.
    for name in ["reports", "tables", "plots", "forecasting", "run_status.txt"]:
        source = dataset_output / name
        if not source.exists():
            continue
        destination = legacy_root / name
        if destination.exists():
            # If the migration has already happened once, preserve both snapshots.
            timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
            destination = legacy_root / f"{source.stem}_{timestamp}{source.suffix}" if source.is_file() else legacy_root / f"{name}_{timestamp}"
        shutil.move(str(source), str(destination))


def seed_current_story_artifacts(dataset_output: Path, current_output: Path) -> None:
    """Promote known-good legacy/history evidence into empty current stage folders."""
    legacy_root = dataset_output / "legacy" / "pre_current_refactor"
    stage0_output = current_output / "stage_0_preprocessing"
    if legacy_root.exists():
        # Stage 0 evidence lives in the old flat preprocessing reports/tables/plots.
        if not any(path.is_file() for path in (stage0_output / "reports").rglob("*")):
            _copy_file_if_missing(legacy_root / "reports" / "dataset_overview.md", stage0_output / "reports" / "dataset_overview.md")
            _copy_file_if_missing(
                legacy_root / "reports" / "data_preparation_report.md",
                stage0_output / "reports" / "data_preparation_report.md",
            )
            _copy_file_if_missing(
                legacy_root / "reports" / "target_profiling_report.md",
                stage0_output / "reports" / "target_profiling_report.md",
            )
        if not any(path.is_file() for path in (stage0_output / "tables").rglob("*")):
            _merge_tree_if_present(
                legacy_root / "tables" / "pre_forecasting_summary",
                stage0_output / "tables" / "pre_forecasting_summary",
            )
            _copy_file_if_missing(
                legacy_root / "tables" / "pre_forecasting_summary.xlsx",
                stage0_output / "tables" / "pre_forecasting_summary.xlsx",
            )
        if not any(path.is_file() for path in (stage0_output / "plots").rglob("*")):
            for plot_folder in ["exploratory", "pre_forecasting", "reduced_subsets"]:
                _merge_tree_if_present(legacy_root / "plots" / plot_folder, stage0_output / "plots" / plot_folder)

    stage1_output = current_output / "stage_1_screening"
    if not any(path.is_file() for path in stage1_output.rglob("*")):
        # Stage 1 evidence is the archived 72-fit one-step MLP screening run.
        stage1_archive = find_stage1_screening_archive(dataset_output / "history")
        if stage1_archive is not None:
            _merge_tree_if_present(stage1_archive / "reports", stage1_output / "reports")
            _merge_tree_if_present(stage1_archive / "tables", stage1_output / "tables")
            _merge_tree_if_present(stage1_archive / "plots", stage1_output / "plots")

def find_stage1_screening_archive(history_root: Path) -> Path | None:
    """Find the latest archived run that contains the full one-step MLP screening evidence."""
    if not history_root.exists():
        return None
    candidates: list[tuple[str, Path]] = []
    for manifest_path in history_root.glob("*/run_manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        policy = manifest.get("forecasting_policy", {})
        active_stage = str(policy.get("active_stage", ""))
        horizon = str(policy.get("experimental_protocol", {}).get("forecast_horizon", ""))
        trained_count = int(str(manifest.get("trained_model_count", "0") or "0"))
        run_tag = str(manifest.get("run_tag", ""))
        if (
            horizon == "1step"
            and trained_count >= 72
            and (active_stage == "all_candidates_1step_review" or "1step-review" in run_tag)
        ):
            candidates.append((str(manifest.get("run_created_at", manifest_path.parent.name)), manifest_path.parent))
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: item[0])[-1][1]

def _merge_tree_if_present(source: Path, destination: Path) -> None:
    # Archived reports may have nested folders; merge into the stage tree.
    if source.exists():
        shutil.copytree(source, destination, dirs_exist_ok=True)


def _copy_file_if_missing(source: Path, destination: Path) -> None:
    # A generated report takes precedence over its archived copy.
    if source.exists() and not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def prepare_output_tree(
    dataset_output: Path,
    dataset_data_dir: Path,
    preserve_forecasting_outputs: bool = False,
) -> None:
    """Remove obsolete generated folders from the previous output layout."""
    obsolete_paths = [
        dataset_output / "data",
        dataset_output / "data_quality.md",
        dataset_output / "distribution_analysis.md",
        dataset_output / "exploration_findings.md",
        dataset_output / "feature_selection_note.json",
        dataset_output / "granularity_analysis.md",
        dataset_output / "outlier_analysis.md",
        dataset_output / "physical_analysis.md",
        dataset_output / "presentation_findings.md",
        dataset_output / "smoothing_differencing_analysis.md",
        dataset_output / "plots" / "distribution",
        dataset_output / "plots" / "outliers",
        dataset_output / "plots" / "preprocessing",
        dataset_data_dir / "feature_selection_note.json",
    ]
    if not preserve_forecasting_outputs:
        obsolete_paths.extend(
            [
                dataset_output / "forecasting",
                dataset_output / "plots",
                dataset_output / "reports",
                dataset_output / "tables",
            ]
        )
    for path in obsolete_paths:
        remove_generated_path(path, dataset_output, dataset_data_dir)


def remove_generated_path(path: Path, dataset_output: Path, dataset_data_dir: Path) -> None:
    resolved_path = path.resolve()
    allowed_roots = [dataset_output.resolve(), dataset_data_dir.resolve()]
    if not any(resolved_path == root or root in resolved_path.parents for root in allowed_roots):
        raise ValueError(f"Refusing to remove path outside generated output roots: {resolved_path}")
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def sanitize_run_tag(tag: str) -> str:
    if not tag:
        return ""
    normalized = re.sub(r"[^A-Za-z0-9_-]+", "-", tag).strip("-_")
    return normalized.lower()


class ForecastingOutputPaths(NamedTuple):
    # Named fields give the run and its writers a shared, immutable bundle of paths.
    forecasts: Path
    reports: Path
    plots: Path
    tables: Path


def forecasting_output_paths(stage_output: Path, forecasting_config: dict[str, Any]) -> ForecastingOutputPaths:
    reports = stage_output / "reports"
    plots = stage_output / "plots"
    # Shared stages nest reports and plots under forecasting. Path /= appends the folder name.
    if not is_model_specific_stage(forecasting_config):
        reports /= "forecasting"
        plots /= "forecasting"
    return ForecastingOutputPaths(stage_output / "forecasting", reports, plots, stage_output / "tables")


def log_step(message: str) -> None:
    print(f"[orchestrator] {message}", flush=True)


def write_run_status(path: Path, message: str) -> None:
    timestamp = datetime.now().isoformat(timespec="seconds")
    path.write_text(f"{timestamp} | {message}\n", encoding="utf-8")


def replay_json_value(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "Z")
    raise TypeError(f"Unsupported value {type(value)}")


def replay_csv_bytes(rows: list[dict], columns: list[str]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: replay_json_value(value) if isinstance(value, datetime) else value
                         for key, value in row.items()})
    return buffer.getvalue().encode("utf-8")


def write_csv_output(frame: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.name}.tmp")
    frame.to_csv(temp_path, index=False)
    temp_path.replace(output_path)

def write_table_bundle(output_dir: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Keep CSV inputs for plot refreshes and an Excel workbook for inspection."""
    output_dir.mkdir(parents=True, exist_ok=True)
    write_excel_workbook(output_dir.with_suffix(".xlsx"), tables)
    for table_name, frame in tables.items():
        write_csv_output(frame, output_dir / f"{table_name}.csv")


def write_excel_workbook(output_path: Path, tables: dict[str, pd.DataFrame]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.name}.tmp.xlsx")
    import pandas as pd

    with pd.ExcelWriter(temp_path) as writer:
        for sheet_name, frame in tables.items():
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    temp_path.replace(output_path)


def write_forecasting_summary_tables(
    output_dir: Path,
    forecasting_results: dict[str, dict[str, pd.DataFrame]],
) -> None:
    """Write the compact forecasting summary tables used in the reports."""
    tables = {}
    for analysis_name, result_frames in forecasting_results.items():
        for frame_name, frame in result_frames.items():
            if frame_name in {
                "forecasts",
                "arima_forecasts",
                "exponential_smoothing_forecasts",
                "lstm_forecasts",
                "mlp_forecasts",
                "multivariate_lstm_forecasts",
                "arimax_forecasts",
                "lstm_training_history",
                "mlp_training_history",
                "multivariate_lstm_training_history",
                "scaled_target",
                "mlp_metrics",
                "mlp_parameter_effects",
            }:
                continue
            if frame.empty:
                continue
            table_name = f"{analysis_name}_{frame_name}"
            tables[table_name] = frame
    if tables:
        write_table_bundle(output_dir, tables)
    else:
        output_dir.with_suffix(".xlsx").unlink(missing_ok=True)

    # This directory contains only generated summaries for the active run.
    expected_csvs = {f"{name}.csv" for name in tables}
    for path in output_dir.glob("*.csv"):
        if path.name not in expected_csvs:
            path.unlink()
