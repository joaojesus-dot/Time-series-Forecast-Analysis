"""Prepare boiler datasets and Stage 0 diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ..forecasting.artifacts import log_step, write_csv_output, write_run_status, write_table_bundle
from ..plots import (
    write_plot_specs,
    write_stage0_data_trust_and_aggregation_plots,
    write_target_correlation_barplots,
    write_target_profiling_plots,
)
from . import (
    build_feature_subset,
    build_granularity_versions,
    build_scaled_target_transform_series,
    build_target_transform_series,
    change_granularity,
    load_repaired_boiler_frame,
)
from .exploration import (
    build_granularity_summary,
    build_stationarity_summary,
    build_target_autocorrelation_summary,
    build_target_correlation_summary,
    summarize_target_transforms,
    summarize_variables,
)
from .extraction import DATASET_ANALYZERS, build_boiler_quality_summary
from ..reports import write_documentation_outputs


# Stage 0 builds these values once. The dataclass generates the constructor for the named fields.
@dataclass
class PreprocessingSummaries:
    tables: dict[str, pd.DataFrame]
    distributions: pd.DataFrame
    profiling_datasets: dict[str, pd.DataFrame]
    transform_series: list[dict[str, Any]]
    scaling_series: list[dict[str, Any]]


def run_preprocessing_stage(
    dataset_data_dir: Path,
    stage_output: Path,
    feature_selection: dict[str, Any],
    preprocessing_config: dict[str, Any],
    plot_config: dict[str, Any],
    forecasting_protocol: dict[str, Any],
    status_path: Path,
) -> dict[str, pd.DataFrame]:
    """Prepare boiler datasets and write the Stage 0 reports, tables and plots."""
    target_column = str(feature_selection["target_column"])
    candidate_b_features = list(feature_selection["candidate_b_features"])
    candidate_c_features = list(feature_selection["candidate_c_features"])
    granularity_options = preprocessing_config["granularity_options"]
    resampling_policy = preprocessing_config["resampling_policy"]
    derived_data_output = dataset_data_dir / "derived"
    reports_output = stage_output / "reports"
    tables_output = stage_output / "tables"
    plots_output = stage_output / "plots"
    exploratory_plots_output = plots_output / "exploratory"
    reduced_plots_output = plots_output / "reduced_subsets"
    pre_forecasting_plots_output = plots_output / "pre_forecasting"
    profiling_plots_output = pre_forecasting_plots_output / "target_profiling"
    correlation_plots_output = pre_forecasting_plots_output / "target_correlations"
    for directory in (reports_output, tables_output, exploratory_plots_output, reduced_plots_output,
                      profiling_plots_output, correlation_plots_output, derived_data_output):
        directory.mkdir(parents=True, exist_ok=True)

    log_step("Loading quality reports and repaired boiler data.")
    quality_report = DATASET_ANALYZERS["chinese_boiler_dataset"](dataset_data_dir)
    quality_summary = build_boiler_quality_summary(dataset_data_dir)

    repaired = load_repaired_boiler_frame(dataset_data_dir)

    raw_input_path = dataset_data_dir / "data.csv"
    raw_input_frame = pd.read_csv(raw_input_path) if raw_input_path.exists() else pd.DataFrame()

    # Build the reduced feature subsets used by the reports and forecasts.
    log_step("Building reduced feature subsets and granularity versions.")
    subset_b_base = build_feature_subset(repaired, target_column, candidate_b_features)
    subset_c_base = build_feature_subset(repaired, target_column, candidate_c_features)

    # Generate the raw and aggregated Candidate B datasets.
    subset_b_datasets = build_granularity_versions(
        subset_b_base,
        granularity_options,
        dataset_name="subset_B",
        timestamp_column=str(resampling_policy["timestamp_column"]),
        resampling_policy=resampling_policy,
    )
    subset_c_datasets = build_granularity_versions(
        subset_c_base,
        granularity_options,
        dataset_name="subset_C",
        timestamp_column=str(resampling_policy["timestamp_column"]),
        resampling_policy=resampling_policy,
    )
    datasets = subset_b_datasets | subset_c_datasets
    # Finish preparing all frames before replacing any existing derived CSV.
    repaired_path = derived_data_output / "boiler_repaired.csv"
    derived_frames = {
        repaired_path.stem: repaired,
        "subset_C": subset_c_base,
        "subset_B": subset_b_datasets["subset_B_raw"],
        **datasets,
    }
    for id_key, dataset in derived_frames.items():
        write_csv_output(dataset, derived_data_output / f"{id_key}.csv")
    log_step(f"Wrote derived datasets to {derived_data_output}.")
    write_run_status(status_path, f"wrote derived datasets to {derived_data_output}")

    # Both subsets are available to forecasting. Stage 0 profiles the target and correlations on subset B.
    summaries = build_preprocessing_summaries(
        subset_b_datasets, target_column, granularity_options, resampling_policy,
        plot_config["smoothing_windows"], forecasting_protocol, status_path,
    )
    tables = summaries.tables
    write_table_bundle(tables_output / "pre_forecasting_summary", tables)
    log_step(f"Wrote pre-forecasting summary tables to {tables_output / 'pre_forecasting_summary'}.")
    write_run_status(status_path, "writing preprocessing plots")

    # Plot specs refer to frames by key. Give the plot writers the same data used by the summary tables.
    frames = {
        "repaired": repaired,
        "subset_C": subset_c_base,
        "smoothing_summary": tables["target_transforms"],
        "scaling_summary": tables["target_scaling_comparison"],
        **subset_b_datasets,
    }
    output_dirs = {
        "exploratory_plots": exploratory_plots_output,
        "reduced_plots": reduced_plots_output,
        "pre_forecasting_plots": pre_forecasting_plots_output,
    }
    write_plot_specs(
        build_boiler_plot_specs(
            plot_config,
            target_column,
            subset_b_datasets,
            summaries.transform_series,
            summaries.scaling_series,
            output_dirs,
        ),
        frames,
    )
    write_target_profiling_plots(
        summaries.profiling_datasets,
        target_column,
        profiling_plots_output,
        timestamp_column=str(resampling_policy["timestamp_column"]),
    )
    write_stage0_data_trust_and_aggregation_plots(
        repaired=repaired,
        subset_b_datasets=subset_b_datasets,
        target_column=target_column,
        output_dir=pre_forecasting_plots_output / "data_trust_and_aggregation",
        timestamp_column=str(resampling_policy["timestamp_column"]),
        raw_frame=raw_input_frame,
    )
    write_target_correlation_barplots(tables["target_correlations"], correlation_plots_output)
    log_step("Wrote preprocessing plots.")
    write_run_status(status_path, "writing documentation reports")

    write_documentation_outputs(
        reports_dir=reports_output,
        repaired_filename=repaired_path.as_posix(),
        target_column=target_column,
        feature_selection=feature_selection,
        quality_report=quality_report,
        quality_summary=quality_summary,
        resampling_policy=resampling_policy,
        scaling_method=str(forecasting_protocol["scaling"]["method"]),
        scaling_methods=configured_scaling_methods(forecasting_protocol),
        granularity_summary=tables["granularity"],
        distribution_summary=summaries.distributions,
        smoothing_summary=tables["target_transforms"],
        scaling_summary=tables["target_scaling_comparison"],
        autocorrelation_summary=tables["target_autocorrelation"],
        stationarity_summary=tables["target_stationarity"],
        correlation_summary=tables["target_correlations"],
    )
    log_step("Wrote documentation reports.")
    return datasets


def build_preprocessing_summaries(
    subset_b_datasets: dict[str, pd.DataFrame],
    target_column: str,
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    smoothing_windows: dict[str, int],
    forecasting_protocol: dict[str, Any],
    status_path: Path,
) -> PreprocessingSummaries:
    profiling_granularities = set(forecasting_protocol.get("profiling_granularities", []))
    scaling_methods = configured_scaling_methods(forecasting_protocol)
    train_fraction = float(forecasting_protocol["splits"]["train"])

    granularity_summary = build_granularity_summary(subset_b_datasets, dataset_name="subset_B")
    distribution_summary = summarize_variables(subset_b_datasets)
    profiling_datasets = {
        id_key: dataset
        for id_key, dataset in subset_b_datasets.items()
        if id_key.rsplit("_", 1)[-1] in profiling_granularities
    }

    # Build the cached target transforms used by the preparation summaries and plots.

    log_step("Building preprocessing summaries and target diagnostics.")
    write_run_status(status_path, "building target transform summaries")
    transform_series = build_target_transform_series(subset_b_datasets, target_column, smoothing_windows)
    smoothing_summary = summarize_target_transforms(transform_series, target_column)
    log_step("Built smoothing and differencing summaries.")
    write_run_status(status_path, "building scaling comparison summaries")
    scaling_series = build_scaled_target_transform_series(
        subset_b_datasets,
        target_column,
        smoothing_windows,
        scaling_methods,
        train_fraction,
        timestamp_column=str(resampling_policy["timestamp_column"]),
    )
    scaling_comparison_summary = summarize_target_transforms(scaling_series, target_column)
    log_step("Built scaling comparison summaries.")
    write_run_status(status_path, "building autocorrelation, stationarity, and correlation summaries")
    autocorrelation_summary = build_target_autocorrelation_summary(
        profiling_datasets,
        target_column,
        granularity_options,
        str(resampling_policy["input_frequency"]),
    )
    stationarity_summary = build_stationarity_summary(profiling_datasets, target_column)
    correlation_summary = build_target_correlation_summary(profiling_datasets, target_column)
    log_step("Built autocorrelation, stationarity, and correlation summaries.")

    tables = {
        "granularity": granularity_summary,
        "target_distribution": distribution_summary[distribution_summary["variable"] == target_column],
        "target_transforms": smoothing_summary,
        "target_scaling_comparison": scaling_comparison_summary,
        "target_autocorrelation": autocorrelation_summary,
        "target_stationarity": stationarity_summary,
        "target_correlations": correlation_summary,
    }
    return PreprocessingSummaries(tables, distribution_summary, profiling_datasets, transform_series, scaling_series)


def configured_scaling_methods(protocol: dict[str, Any]) -> list[str]:
    scaling = protocol["scaling"]
    method = str(scaling["method"])
    methods = [str(option) for option in scaling.get("comparison_methods", [method])]
    return methods if method in methods else [method, *methods]


def load_forecasting_inputs(
    derived_data_dir: Path, forecasting_config: dict[str, Any], timestamp_column: str,
) -> dict[str, pd.DataFrame]:
    """Load Stage 0 datasets, reusing Stage 4 feature sets when already available."""
    protocol = forecasting_config["experimental_protocol"]
    dataset_prefix = str(protocol["dataset_prefix"])
    feature_sets = forecasting_config.get("multivariate", {}).get("feature_sets", [])
    if not str(forecasting_config.get("active_stage", "")).startswith("stage_4_") or not isinstance(feature_sets, list):
        feature_sets = []
    return load_derived_forecasting_datasets(
        # All candidates use the scaler fitted on the raw chronological training split.
        derived_data_dir, dataset_prefix, list(dict.fromkeys(["raw", *protocol["target_granularities"]])),
        timestamp_column,
        additional_dataset_prefixes=[str(feature_set) for feature_set in feature_sets],
    )


def load_derived_forecasting_datasets(
    derived_data_dir: Path,
    dataset_prefix: str,
    target_granularities: list[str],
    timestamp_column: str,
    additional_dataset_prefixes: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    datasets = {}
    missing_paths = []
    # The primary subset is required at every configured cadence. Additional Stage 4 subsets are optional.
    prefixes = [dataset_prefix, *(additional_dataset_prefixes or [])]
    for prefix in dict.fromkeys(prefixes):
        for granularity in target_granularities:
            id_key = f"{prefix}_{granularity}"
            path = derived_data_dir / f"{id_key}.csv"
            if not path.exists():
                if prefix == dataset_prefix:
                    missing_paths.append(path)
                continue
            frame = pd.read_csv(path)
            if timestamp_column not in frame.columns:
                raise ValueError(f"Derived dataset '{path}' is missing timestamp column '{timestamp_column}'.")
            frame[timestamp_column] = pd.to_datetime(frame[timestamp_column], errors="coerce")
            if frame[timestamp_column].isna().any():
                raise ValueError(f"Derived dataset '{path}' has invalid timestamps in '{timestamp_column}'.")
            datasets[id_key] = frame.sort_values(timestamp_column).reset_index(drop=True)

    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(
            "Missing derived forecasting datasets. Run Stage 0 preprocessing first, then retry "
            f"--forecasting-from-derived. Missing: {missing}"
        )
    return datasets


def ensure_feature_set_granularity_dataset(
    datasets: dict[str, pd.DataFrame],
    derived_data_dir: Path,
    feature_set: str,
    granularity: str,
    granularity_options: dict[str, str | None],
    resampling_policy: dict[str, Any],
    timestamp_column: str,
) -> pd.DataFrame:
    """Reuse a prepared subset or build its configured cadence from an older derived CSV."""
    id_key = f"{feature_set}_{granularity}"
    if id_key in datasets:
        return datasets[id_key].copy()

    base_path = derived_data_dir / f"{feature_set}.csv"
    if not base_path.exists():
        raise FileNotFoundError(f"Missing derived feature-set file for Stage 4: {base_path}")
    base_frame = pd.read_csv(base_path)
    if timestamp_column not in base_frame.columns:
        raise ValueError(f"Derived feature-set file '{base_path}' is missing '{timestamp_column}'.")
    output_granularity = None if granularity == "raw" else granularity_options.get(granularity)
    feature_frame = change_granularity(
        base_frame,
        output_granularity,
        timestamp_column=timestamp_column,
        resampling_policy=resampling_policy,
    )
    write_csv_output(feature_frame, derived_data_dir / f"{id_key}.csv")
    datasets[id_key] = feature_frame.copy()
    return feature_frame


def build_boiler_plot_specs(
    plot_config: dict[str, Any],
    target_column: str,
    subset_b_datasets: dict[str, Any],
    transform_series: list[dict[str, Any]],
    scaling_series: list[dict[str, Any]],
    output_dirs: dict[str, Path],
) -> list[dict[str, Any]]:
    # Resolve the dataset keys, target column, transforms, and output paths used by each plot spec.
    dataset_keys = list(subset_b_datasets)
    return [
        _resolve_plot_spec(spec, plot_config, target_column, dataset_keys, transform_series, scaling_series, output_dirs)
        for spec in plot_config["plot_specs"]
    ]


def _resolve_plot_spec(
    spec: dict[str, Any],
    plot_config: dict[str, Any],
    target_column: str,
    dataset_keys: list[str],
    transform_series: list[dict[str, Any]],
    scaling_series: list[dict[str, Any]],
    output_dirs: dict[str, Path],
) -> dict[str, Any]:
    resolved = dict(spec)

    if resolved.pop("groups_ref", None) == "candidate_b_plot_groups":
        resolved["groups"] = plot_config["candidate_b_plot_groups"]
    if resolved.pop("units_ref", None) == "assumed_plot_units":
        resolved["units"] = plot_config["assumed_plot_units"]
    if resolved.pop("dataset_keys_ref", None) == "subset_b_datasets":
        resolved["dataset_keys"] = dataset_keys
    if resolved.pop("target_column_ref", False):
        resolved["target_column"] = target_column
    if resolved.pop("transform_series_ref", False):
        resolved["transform_series"] = transform_series
    if resolved.pop("scaling_series_ref", False):
        resolved["scaling_series"] = scaling_series

    output_dir_ref = resolved.pop("output_dir_ref", None)
    if output_dir_ref:
        resolved["output_dir"] = output_dirs[str(output_dir_ref)]

    output_path_ref = resolved.pop("output_path_ref", None)
    if output_path_ref:
        directory_name, filename = output_path_ref
        resolved["output_path"] = output_dirs[str(directory_name)] / str(filename)

    return resolved
