"""Run forecasts and retain results with their provenance."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd

from .artifacts import (
    ForecastingOutputPaths,
    log_step,
    sanitize_run_tag,
    write_csv_output,
    write_forecasting_summary_tables,
    write_run_status,
)
from ..plots import write_historical_model_metric_plots
from ..reports import (
    build_forecasting_comparison_frame,
    build_forecasting_model_catalog,
    write_experiment_plan,
    write_forecasting_report_suite,
)


def run_forecasting_stage(
    datasets: dict[str, pd.DataFrame],
    target_column: str,
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    forecasting_config: dict[str, Any],
    paths: ForecastingOutputPaths,
    derived_data_dir: Path,
    history_root: Path,
    status_path: Path,
) -> None:
    """Prepare a run, call the forecasting pipeline and record its products."""
    try:
        log_step("Starting forecasting stage.")
        write_run_status(status_path, "starting forecasting stage")
        run_metadata = build_run_metadata(forecasting_config)
        reset_run_outputs(paths, bool(forecasting_config.get("preserve_existing_forecasting_outputs", False)))
        write_experiment_plan(
            output_path=paths.reports / "experiment_plan.md",
            target_column=target_column,
            forecasting_policy=forecasting_config,
            resampling_policy=resampling_policy,
        )

        # Time the backend separately from the directory reset, plan creation and final reporting.
        run_metadata["started_at"] = datetime.now().isoformat(timespec="seconds")
        run_started = perf_counter()
        log_step("Importing forecasting backend.")
        write_run_status(status_path, "importing forecasting backend")
        run_forecasting_pipeline = load_forecasting_pipeline()
        log_step("Running forecasting pipeline.")
        write_run_status(status_path, "running forecasting pipeline")
        results = run_forecasting_pipeline(
            datasets=datasets,
            target_column=target_column,
            granularity_options=granularity_options,
            resampling_policy=resampling_policy,
            forecasting_policy=forecasting_config,
            output_dir=paths.forecasts,
            reports_dir=paths.reports,
            plots_dir=paths.plots,
            derived_data_dir=derived_data_dir,
            timestamp_column=str(resampling_policy["timestamp_column"]),
        )
        run_metadata["finished_at"] = datetime.now().isoformat(timespec="seconds")
        run_metadata["duration_seconds"] = f"{perf_counter() - run_started:.3f}"
        save_run_results(results, target_column, forecasting_config, paths, history_root, run_metadata)
        log_step("Finished forecasting stage.")
        write_run_status(status_path, "finished forecasting stage")
    except Exception as exc:
        write_run_status(status_path, f"failed forecasting stage: {type(exc).__name__}: {exc}")
        raise


def load_forecasting_pipeline() -> Any:
    # Keep model imports out of preprocessing-only and plot-only tasks.
    from .pipeline import run_forecasting_pipeline

    return run_forecasting_pipeline


def reset_run_outputs(paths: ForecastingOutputPaths, preserve_forecasts: bool) -> None:
    """Clear the active run products while retaining forecasts needed to resume a grid."""
    stage_root = paths.forecasts.parent.resolve()
    to_reset = (paths.reports, paths.plots) if preserve_forecasts else (paths.forecasts, paths.reports, paths.plots)
    # Check every destination before rmtree can remove a directory and all its contents.
    for directory in to_reset:
        if stage_root not in directory.resolve().parents:
            raise ValueError(f"Refusing to reset forecasting artifacts outside {stage_root}: {directory}")
    for directory in to_reset:
        if directory.is_dir():
            shutil.rmtree(directory)
        else:
            directory.unlink(missing_ok=True)
        directory.mkdir(parents=True, exist_ok=True)
    paths.forecasts.mkdir(parents=True, exist_ok=True)


def save_run_results(
    results: dict[str, dict[str, pd.DataFrame]],
    target_column: str,
    forecasting_config: dict[str, Any],
    paths: ForecastingOutputPaths,
    history_root: Path,
    metadata: dict[str, str],
) -> None:
    """Publish the active summaries, then preserve a snapshot in the local archive."""
    comparison = build_forecasting_comparison_frame(results)
    catalog = build_forecasting_model_catalog(results)
    results["comparison"] = {"model_comparison": comparison, "model_catalog": catalog}
    # The historical Stage 1 archive lookup depends on the MLP run count.
    metadata["trained_model_count"] = str(sum(
        len(results.get(analysis, {}).get(table, ()))
        for analysis, table in (
            ("univariate", "mlp_test_comparison"),
            ("multivariate", "multivariate_lstm_metrics"),
            ("multivariate", "arimax_metrics"),
        )
    ))
    write_forecasting_summary_tables(paths.tables / "forecasting_summary", results)
    write_forecasting_report_suite(paths.reports, target_column, forecasting_config, results)
    archive_forecasting_run(history_root, metadata, forecasting_config, paths, comparison, catalog)


def build_run_metadata(forecasting_config: dict[str, Any]) -> dict[str, str]:
    run_tracking = forecasting_config.get("run_tracking", {})
    now = datetime.now()
    timestamp = now.strftime("%Y%m%dT%H%M%S")
    config_fingerprint = hashlib.sha1(
        json.dumps(forecasting_config, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:8]
    tag = sanitize_run_tag(str(run_tracking.get("tag", "")).strip())
    parts = [now.strftime("%Y%m%dT%H%M%S%f")]
    if tag:
        parts.append(tag)
    parts.append(config_fingerprint)
    run_id = "_".join(parts)
    run_label = f"{timestamp} | {tag or 'untagged'} | {config_fingerprint}"
    return {
        "run_id": run_id,
        "run_label": run_label,
        "run_tag": tag or "untagged",
        "run_created_at": timestamp,
        "config_fingerprint": config_fingerprint,
        "evaluation_scope": "exploratory",
        # Keep source provenance alongside the fingerprint of the effective run configuration.
        **read_git_provenance(),
    }


def read_git_provenance() -> dict[str, str]:
    """Record the checkout without changing Git state or requiring a repository."""
    root = Path(__file__).resolve().parents[2]
    fields = {"git_revision": "unknown", "git_source_dirty": "unknown"}
    for field, args in (
        ("git_revision", ("rev-parse", "HEAD")),
        ("git_source_dirty", ("status", "--porcelain", "--", "python_scripts")),
    ):
        try:
            result = subprocess.run(
                ("git", "--no-optional-locks", "-C", str(root), *args),
                capture_output=True, text=True, timeout=5, check=True,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        value = result.stdout.strip()
        fields[field] = value if field == "git_revision" else str(bool(value)).lower()
    return fields


def archive_forecasting_run(
    history_root: Path,
    run_metadata: dict[str, str],
    forecasting_policy: dict[str, Any],
    paths: ForecastingOutputPaths,
    comparison_frame: pd.DataFrame,
    catalog_frame: pd.DataFrame,
) -> None:
    """Keep local results and their configuration independently of the Git history."""
    tracking = forecasting_policy.get("run_tracking", {})
    if not bool(tracking.get("enabled", True)):
        return

    run_root = history_root / run_metadata["run_id"]
    # Refuse to overwrite an existing run, even if an identifier collides.
    run_root.mkdir(parents=True)
    locations = {
        "forecasting_output_path": (paths.forecasts, run_root / "forecasting"),
        "reports_path": (paths.reports, run_root / "reports" / "forecasting"),
        "tables_path": (paths.tables / "forecasting_summary", run_root / "tables" / "forecasting_summary"),
        "plots_path": (paths.plots, run_root / "plots" / "forecasting"),
    }
    manifest = {**run_metadata, "forecasting_policy": forecasting_policy}
    for field, (source, destination) in locations.items():
        manifest[field] = destination.as_posix()
        if source.is_dir() and (field != "plots_path" or tracking.get("copy_plots", True)):
            shutil.copytree(source, destination)
    workbook = paths.tables / "forecasting_summary.xlsx"
    if workbook.is_file():
        (run_root / "tables").mkdir(exist_ok=True)
        shutil.copy2(workbook, run_root / "tables" / workbook.name)
    (run_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # The archive keeps each run's files. These separate indexes feed comparisons across runs.
    history_tables_dir = history_root / "_comparison"
    history_tables_dir.mkdir(parents=True, exist_ok=True)
    write_run_history_tables(history_tables_dir, run_metadata, comparison_frame, catalog_frame)
    write_historical_model_metric_plots(
        read_history_table(history_tables_dir / "model_runs.csv"), history_root / "_plots",
    )


def write_run_history_tables(
    history_tables_dir: Path,
    run_metadata: dict[str, str],
    comparison_frame: pd.DataFrame,
    catalog_frame: pd.DataFrame,
) -> None:
    comparison_with_run = comparison_frame.copy()
    for key, value in run_metadata.items():
        comparison_with_run[key] = value

    catalog_with_run = catalog_frame.copy()
    for key, value in run_metadata.items():
        catalog_with_run[key] = value

    upsert_history_table(
        history_tables_dir / "model_runs.csv",
        comparison_with_run,
        key_columns=["run_id", "model_key", "split", "granularity", "configuration"],
    )
    upsert_history_table(
        history_tables_dir / "run_catalog.csv",
        catalog_with_run,
        key_columns=["run_id", "model_key"],
    )


def read_history_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def upsert_history_table(path: Path, frame: pd.DataFrame, key_columns: list[str]) -> None:
    if frame.empty:
        return
    existing = read_history_table(path)
    combined = pd.concat([existing, frame], ignore_index=True) if not existing.empty else frame.copy()
    combined = combined.drop_duplicates(subset=key_columns, keep="last")
    write_csv_output(combined, path)
