from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .helpers import *  # noqa: F403

from .arimax import build_arimax_report_sections, build_arima_report_sections
from .exponential_smoothing import build_exponential_smoothing_report_sections
from .lstm import build_lstm_report_sections, build_multivariate_lstm_report_sections
from .stage_3_model_comparison import build_best_univariate_r2_comparison

# Forecasting report suite and cross-model tables.

def write_experiment_plan(
    output_path: Path,
    target_column: str,
    forecasting_policy: dict[str, Any],
    resampling_policy: dict[str, Any],
) -> None:
    """Write the active forecasting protocol in assignment language."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    protocol = forecasting_policy["experimental_protocol"]
    splits = protocol["splits"]
    target_granularities = ", ".join(f"`{value}`" for value in protocol["target_granularities"])
    difference_orders = ", ".join(str(value) for value in protocol.get("differentiation_orders", []))
    smoothing_windows = ", ".join(f"`{value}`" for value in protocol.get("train_only_smoothing_windows", []))
    smoothing_by_granularity = protocol.get("train_only_smoothing_windows_by_granularity", {})
    mlp_config = forecasting_policy.get("univariate", {}).get("mlp", {})
    horizon_notes = forecasting_horizon_notes(str(protocol["forecast_horizon"]))
    lines = [
        "# Experiment Plan",
        "",
        "## Scope",
        f"- Target variable: `{target_column}`.",
        f"- Raw input cadence: `{resampling_policy.get('input_frequency', 'unknown')}`.",
        f"- Modeled aggregation levels: {target_granularities}.",
        "",
        "## Chronological Splits",
        f"- Train: `{float(splits['train']):.0%}` of rows.",
        f"- Test: `{float(splits['test']):.0%}` of rows.",
        "- Test remains strictly after train in time order.",
        "",
        "## Preparation Candidates",
        f"- Scaling method: `{protocol['scaling']['method']}` fitted on train only.",
        f"- Differentiation orders tested: `{difference_orders}`.",
        f"- Default train-only smoothing windows tested: {smoothing_windows}.",
        f"- Per-granularity smoothing windows: `{json.dumps(smoothing_by_granularity)}`.",
        "- Preprocessing candidate count: `18` before MLP learning-rate expansion.",
        "- MLP training run count: `72` because each preprocessing candidate is tested with four learning rates.",
        "- Learning rate is a model hyperparameter, not part of the preprocessing candidate identity.",
        "- Test forecasts are written for every run so reports can be rebuilt without retraining.",
        "",
        "## MLP Rules",
        f"- Lookback window: `{protocol['lookback_window']}`.",
        f"- Forecast horizon: `{protocol['forecast_horizon']}`.",
        *horizon_notes,
        "- Input features: target lags only.",
        "- Hidden architecture: single hidden layer.",
        f"- Engine: `{mlp_config.get('engine', 'neuralforecast')}`.",
        f"- Activation: `{mlp_config.get('activation', 'relu')}`.",
        f"- Optimizer: `{mlp_config.get('optimizer', 'adam')}`.",
        f"- Learning-rate grid: `{json.dumps(mlp_config.get('learning_rate_grid', []))}`.",
        f"- Minimum training steps: `{mlp_config.get('min_steps', 5000)}`.",
        f"- Maximum training steps: `{mlp_config.get('max_steps', 7500)}`.",
        f"- Accelerator: `{mlp_config.get('accelerator', 'auto')}`.",
        f"- Windows batch size: `{mlp_config.get('windows_batch_size', 1024)}`.",
        f"- DataLoader workers: `{mlp_config.get('dataloader_num_workers', 0)}`.",
        f"- DataLoader pin memory: `{mlp_config.get('dataloader_pin_memory', False)}`.",
        f"- Comparison mode: `{mlp_config.get('selection_mode', 'test_comparison')}`.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")

def write_forecasting_report_suite(
    reports_dir: Path,
    target_column: str,
    forecasting_policy: dict[str, Any],
    forecasting_results: dict[str, dict[str, pd.DataFrame]],
) -> None:
    """Write compact forecasting evaluation reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir = reports_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    prune_stale_forecasting_reports(reports_dir, models_dir)

    comparison_frame = build_forecasting_comparison_frame(forecasting_results)
    catalog_frame = build_forecasting_model_catalog(forecasting_results)
    model_specs = collect_forecasting_model_specs(target_column, forecasting_policy, forecasting_results)

    for spec in model_specs:
        (models_dir / f"{spec['model_key']}.md").write_text(build_model_report_markdown(spec), encoding="utf-8")

    (reports_dir / "overview.md").write_text(
        build_forecasting_overview_markdown(target_column, forecasting_policy, catalog_frame, comparison_frame),
        encoding="utf-8",
    )
    (reports_dir / "model_comparison.md").write_text(
        build_model_comparison_markdown(comparison_frame),
        encoding="utf-8",
    )
    univariate_results = forecasting_results.get("univariate", {})
    mlp_test_comparison = univariate_results.get("mlp_test_comparison", pd.DataFrame())
    has_current_mlp_report = any(spec["model_key"] == "univariate_mlp_target_lags" for spec in model_specs)
    if not mlp_test_comparison.empty and has_current_mlp_report:
        mlp_config = forecasting_policy.get("univariate", {}).get("mlp", {})
        selection_mode = str(mlp_config.get("selection_mode", ""))
        should_write_stage2_baseline_set = bool(
            mlp_config.get("use_selected_candidate_combinations", False)
        ) and selection_mode.startswith("stage_2_")
        if should_write_stage2_baseline_set:
            stale_candidate_report = reports_dir / "candidate_selection_report.md"
            if stale_candidate_report.exists():
                stale_candidate_report.unlink()
            (reports_dir / "baseline_candidate_set.md").write_text(
                build_baseline_candidate_set_markdown(target_column, forecasting_policy, mlp_test_comparison),
                encoding="utf-8",
            )
        elif not bool(mlp_config.get("use_selected_candidate_combinations", False)):
            stale_baseline_report = reports_dir / "baseline_candidate_set.md"
            if stale_baseline_report.exists():
                stale_baseline_report.unlink()
            (reports_dir / "candidate_selection_report.md").write_text(
                build_candidate_selection_markdown(target_column, forecasting_policy, mlp_test_comparison),
                encoding="utf-8",
            )
        else:
            for stale_name in ["candidate_selection_report.md", "baseline_candidate_set.md"]:
                stale_path = reports_dir / stale_name
                if stale_path.exists():
                    stale_path.unlink()

def prune_stale_forecasting_reports(reports_dir: Path, models_dir: Path) -> None:
    stale_root_files = [
        "run_manifest.json",
        "run_manifest.md",
        "arima_forecasting.md",
        "univariate_forecasting.md",
        "candidate_selection_report.md",
        "baseline_candidate_set.md",
    ]
    for filename in stale_root_files:
        path = reports_dir / filename
        if path.exists():
            path.unlink()
    for path in models_dir.glob("*.md"):
        path.unlink()

def build_forecasting_model_catalog(forecasting_results: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    univariate_results = forecasting_results.get("univariate", {})
    if not univariate_results.get("arima_metrics", pd.DataFrame()).empty:
        rows.append(
            {
                "model_key": "univariate_arima",
                "model_label": "Univariate ARIMA",
                "status": "evaluated",
                "granularity_count": int(univariate_results["arima_metrics"]["granularity"].nunique()),
                "report_path": "models/univariate_arima.md",
            }
        )
    if not univariate_results.get("exponential_smoothing_metrics", pd.DataFrame()).empty:
        rows.append(
            {
                "model_key": "univariate_exponential_smoothing",
                "model_label": "Univariate Exponential Smoothing",
                "status": "evaluated",
                "granularity_count": int(univariate_results["exponential_smoothing_metrics"]["granularity"].nunique()),
                "report_path": "models/univariate_exponential_smoothing.md",
            }
        )
    if not univariate_results.get("mlp_test_comparison", pd.DataFrame()).empty:
        rows.append(
            {
                "model_key": "univariate_mlp_target_lags",
                "model_label": "Univariate MLP Target Lags",
                "status": "evaluated",
                "granularity_count": int(univariate_results["mlp_test_comparison"]["granularity"].nunique()),
                "report_path": "models/univariate_mlp_target_lags.md",
            }
        )
    if not univariate_results.get("lstm_test_comparison", pd.DataFrame()).empty:
        rows.append(
            {
                "model_key": "univariate_lstm",
                "model_label": "Univariate LSTM",
                "status": "evaluated",
                "granularity_count": int(univariate_results["lstm_test_comparison"]["granularity"].nunique()),
                "report_path": "models/univariate_lstm.md",
            }
        )
    multivariate_results = forecasting_results.get("multivariate", {})
    if not multivariate_results.get("multivariate_lstm_metrics", pd.DataFrame()).empty:
        rows.append(
            {
                "model_key": "multivariate_lstm",
                "model_label": "Multivariate LSTM",
                "status": "evaluated",
                "granularity_count": int(multivariate_results["multivariate_lstm_metrics"]["granularity"].nunique()),
                "report_path": "models/multivariate_lstm.md",
            }
        )
    if not multivariate_results.get("arimax_metrics", pd.DataFrame()).empty:
        rows.append(
            {
                "model_key": "arimax",
                "model_label": "ARIMAX",
                "status": "evaluated",
                "granularity_count": int(multivariate_results["arimax_metrics"]["granularity"].nunique()),
                "report_path": "models/arimax.md",
            }
        )
    return pd.DataFrame(rows)

def build_forecasting_comparison_frame(
    forecasting_results: dict[str, dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    rows = []
    univariate_results = forecasting_results.get("univariate", {})
    for row in univariate_results.get("arima_metrics", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "univariate_arima",
                "model_label": "Univariate ARIMA",
                "split": "test",
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("fit_seconds"),
                "configuration": (
                    f"{row.get('evaluation_mode', 'direct_test_path')} | "
                    f"ARIMA({row['p']},{row['d']},{row['q']})"
                ),
            }
        )
    for row in univariate_results.get("exponential_smoothing_metrics", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "univariate_exponential_smoothing",
                "model_label": "Univariate Exponential Smoothing",
                "split": "test",
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("fit_seconds"),
                "configuration": (
                    f"{row.get('evaluation_mode', 'rolling_horizon')} | {row.get('smoothing_model_family', '')} | "
                    f"alpha={row.get('alpha', '')} beta={row.get('beta', '')}"
                ),
            }
        )
    for row in univariate_results.get("mlp_test_comparison", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "univariate_mlp_target_lags",
                "model_label": "Univariate MLP Target Lags",
                "split": row["split"],
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("training_seconds"),
                "configuration": (
                    f"{row['transform_name']} | smooth={row['training_smoothing_window']} | "
                    f"lr={row['learning_rate_init']}"
                ),
            }
        )
    for row in univariate_results.get("lstm_test_comparison", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "univariate_lstm",
                "model_label": "Univariate LSTM",
                "split": row["split"],
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("training_seconds"),
                "configuration": (
                    f"{row['model_variant']} | "
                    f"encoder_layers={row['encoder_n_layers']} | "
                    f"hidden={row['encoder_hidden_size']} | lr={row['learning_rate_init']}"
                ),
            }
        )
    multivariate_results = forecasting_results.get("multivariate", {})
    for row in multivariate_results.get("multivariate_lstm_metrics", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "multivariate_lstm",
                "model_label": "Multivariate LSTM",
                "split": row["split"],
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("training_seconds"),
                "configuration": (
                    f"{row['feature_set']} | hist_exog={row.get('hist_exog_count', '')} | "
                    f"encoder_layers={row.get('encoder_n_layers', '')} | "
                    f"dropout={row.get('encoder_dropout', '')} | lr={row.get('learning_rate_init', '')}"
                ),
            }
        )
    for row in multivariate_results.get("arimax_metrics", pd.DataFrame()).to_dict("records"):
        rows.append(
            {
                "model_key": "arimax",
                "model_label": "ARIMAX",
                "split": row.get("split", "test"),
                "granularity": row["granularity"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "mape": row["mape"],
                "smape": row["smape"],
                "bias": row["bias"],
                "r2": row.get("r2"),
                "runtime_seconds": row.get("fit_seconds"),
                "configuration": (
                    f"{row.get('feature_set', '')} | {row.get('evaluation_mode', 'rolling_horizon')} | "
                    f"ARIMAX({row.get('p', '')},{row.get('d', '')},{row.get('q', '')})"
                ),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["mae_rank"] = frame.groupby(["split", "granularity"])["mae"].rank(method="dense")
    frame["r2_rank"] = frame.groupby(["split", "granularity"])["r2"].rank(method="dense", ascending=False)
    return frame.sort_values(["split", "granularity", "r2_rank", "rmse", "mae"]).reset_index(drop=True)

def collect_forecasting_model_specs(
    target_column: str,
    forecasting_policy: dict[str, Any],
    forecasting_results: dict[str, dict[str, pd.DataFrame]],
) -> list[dict[str, Any]]:
    protocol = forecasting_policy["experimental_protocol"]
    specs = []
    univariate_results = forecasting_results.get("univariate", {})

    arima_metrics = univariate_results.get("arima_metrics", pd.DataFrame())
    if not arima_metrics.empty:
        specs.append(
            {
                "model_key": "univariate_arima",
                "model_label": "Univariate ARIMA",
                "target_column": target_column,
                "protocol": protocol,
                "config": forecasting_policy.get("univariate", {}).get("arima", forecasting_policy.get("arima", {})),
                "metrics": arima_metrics,
                "sections": build_arima_report_sections(arima_metrics, forecasting_policy),
            }
        )

    exponential_smoothing_metrics = univariate_results.get("exponential_smoothing_metrics", pd.DataFrame())
    if not exponential_smoothing_metrics.empty:
        specs.append(
            {
                "model_key": "univariate_exponential_smoothing",
                "model_label": "Univariate Exponential Smoothing",
                "target_column": target_column,
                "protocol": protocol,
                "config": forecasting_policy.get("univariate", {}).get("exponential_smoothing", {}),
                "metrics": exponential_smoothing_metrics,
                "sections": build_exponential_smoothing_report_sections(
                    exponential_smoothing_metrics,
                    univariate_results.get("exponential_smoothing_top3_parameters", pd.DataFrame()),
                    forecasting_policy,
                ),
            }
        )

    mlp_test_comparison = univariate_results.get("mlp_test_comparison", pd.DataFrame())
    if not mlp_test_comparison.empty:
        specs.append(
            {
                "model_key": "univariate_mlp_target_lags",
                "model_label": "Univariate MLP Target Lags",
                "target_column": target_column,
                "protocol": protocol,
                "config": forecasting_policy.get("univariate", {}).get("mlp", {}),
                "metrics": mlp_test_comparison,
                "sections": [
                    {
                        "title": "Test Comparison Metrics",
                        "body": dataframe_to_markdown(
                            mlp_test_comparison,
                            [
                                "split",
                                "granularity",
                                "candidate_label",
                                "selection_mode",
                                "difference_order",
                                "training_smoothing_window",
                                "learning_rate_init",
                                "min_steps",
                                "max_steps",
                                "training_seconds",
                                "mae",
                                "rmse",
                                "r2",
                            ],
                        ),
                    },
                    {
                        "title": "Prepared Windows",
                        "body": dataframe_to_markdown(
                            univariate_results.get("mlp_window_summary", pd.DataFrame()),
                            [
                                "granularity",
                                "candidate_label",
                                "transform_name",
                                "training_smoothing_window",
                                "train_windows",
                                "test_windows",
                            ],
                        ),
                    },
                ],
            }
        )

    lstm_test_comparison = univariate_results.get("lstm_test_comparison", pd.DataFrame())
    if not lstm_test_comparison.empty:
        specs.append(
            {
                "model_key": "univariate_lstm",
                "model_label": "Univariate LSTM",
                "target_column": target_column,
                "protocol": protocol,
                "config": forecasting_policy.get("univariate", {}).get("lstm", {}),
                "metrics": lstm_test_comparison,
                "sections": build_lstm_report_sections(
                    lstm_test_comparison,
                    univariate_results.get("lstm_training_summary", pd.DataFrame()),
                    univariate_results.get("mlp_test_comparison", pd.DataFrame()),
                    univariate_results.get("arima_metrics", pd.DataFrame()),
                    univariate_results.get("exponential_smoothing_metrics", pd.DataFrame()),
                ),
            }
        )
    multivariate_results = forecasting_results.get("multivariate", {})
    multivariate_lstm_metrics = multivariate_results.get("multivariate_lstm_metrics", pd.DataFrame())
    if not multivariate_lstm_metrics.empty:
        specs.append(
            {
                "model_key": "multivariate_lstm",
                "model_label": "Multivariate LSTM",
                "target_column": target_column,
                "protocol": protocol,
                "config": forecasting_policy.get("multivariate", {}).get("lstm", {}),
                "metrics": multivariate_lstm_metrics,
                "sections": build_multivariate_lstm_report_sections(
                    multivariate_lstm_metrics,
                    multivariate_results.get("multivariate_lstm_feature_sets", pd.DataFrame()),
                    forecasting_policy,
                ),
            }
        )
    arimax_metrics = multivariate_results.get("arimax_metrics", pd.DataFrame())
    if not arimax_metrics.empty:
        specs.append(
            {
                "model_key": "arimax",
                "model_label": "ARIMAX",
                "target_column": target_column,
                "protocol": protocol,
                "config": forecasting_policy.get("multivariate", {}).get("arimax", {}),
                "metrics": arimax_metrics,
                "sections": build_arimax_report_sections(
                    arimax_metrics,
                    multivariate_results.get("arimax_feature_sets", pd.DataFrame()),
                    multivariate_results.get("arimax_top_models", pd.DataFrame()),
                    forecasting_policy,
                ),
            }
        )
    return specs

def build_forecasting_overview_markdown(
    target_column: str,
    forecasting_policy: dict[str, Any],
    catalog_frame: pd.DataFrame,
    comparison_frame: pd.DataFrame,
) -> str:
    protocol = forecasting_policy["experimental_protocol"]
    best_rows = summarize_best_results(comparison_frame)
    horizon_notes = forecasting_horizon_notes(str(protocol["forecast_horizon"]))
    return "\n".join(
        [
            "# Forecasting Evaluation",
            "",
            "## Scope",
            f"- Target variable: `{target_column}`.",
            f"- Modeled granularities: `{', '.join(protocol['target_granularities'])}`.",
            f"- Forecast horizon: `{protocol['forecast_horizon']}`.",
            f"- Lookback window: `{protocol['lookback_window']}`.",
            *horizon_notes,
            "",
            "## Implemented Models",
            dataframe_to_markdown(catalog_frame, ["model_label", "status", "granularity_count", "report_path"]),
            "",
            "## Reported Results By Split And Granularity",
            dataframe_to_markdown(best_rows, ["split", "granularity", "model_label", "mae", "rmse", "r2", "configuration"]),
        ]
    )

def build_model_comparison_markdown(comparison_frame: pd.DataFrame) -> str:
    top_rows = top_n_by_group(comparison_frame, ["split", "granularity"], 5)
    model_keys = set(comparison_frame.get("model_key", pd.Series(dtype=str)).astype(str))
    is_stage1_screening = model_keys == {"univariate_mlp_target_lags"} and comparison_frame.get(
        "configuration", pd.Series(dtype=str)
    ).astype(str).str.contains("stage_1|1step", case=False).any()
    horizon_note = (
        "- Metrics are ranked within each granularity because `1step` is a different real-time horizon for raw, 30s, and 1min."
        if comparison_frame.get("configuration", pd.Series(dtype=str)).astype(str).str.contains("1step", case=False).any()
        else "- Metrics are ranked within each granularity and should be interpreted with the active run horizon."
    )
    purpose_lines = (
        [
            "- Stage 1 compares MLP screening runs only; it is used to reduce preprocessing candidates, not to select the final project model.",
            horizon_note,
            "- The full 72-run metric table remains in `tables/forecasting_summary/univariate_mlp_test_comparison.csv`.",
        ]
        if is_stage1_screening
        else [
            "- This report summarizes the scored forecasting runs for the active stage.",
            "- Model selection is based on R2, with RMSE and MAE used as secondary checks.",
            "- MAPE and SMAPE are omitted from the narrative because the active target is scaled/differenced.",
            horizon_note,
        ]
    )
    return "\n".join(
        [
            "# Model Comparison",
            "",
            "## Purpose",
            *purpose_lines,
            "",
            "## Top Five Runs Per Granularity",
            dataframe_to_markdown(
                top_rows,
                [
                    "split",
                    "granularity",
                    "r2_rank",
                    "model_label",
                    "mae",
                    "rmse",
                    "bias",
                    "r2",
                    "runtime_seconds",
                    "configuration",
                ],
            ),
        ]
    )

def build_candidate_selection_markdown(
    target_column: str,
    forecasting_policy: dict[str, Any],
    mlp_test_comparison: pd.DataFrame,
) -> str:
    protocol = forecasting_policy["experimental_protocol"]
    screening_horizon = str(protocol["forecast_horizon"])
    project_horizon = "3min"
    candidate_notes = forecasting_policy.get("candidate_selection_notes", {})
    selected_config = list(forecasting_policy.get("candidate_selections", {}).get("candidate_per_granularity", []))
    best_by_candidate = build_best_mlp_rows_by_preprocessing_candidate(mlp_test_comparison)
    selected_rows = match_selected_stage1_candidate_rows(best_by_candidate, selected_config)
    best_by_granularity = (
        mlp_test_comparison.sort_values(["granularity", "mae", "rmse", "learning_rate_init"])
        .groupby("granularity", as_index=False)
        .head(3)
    )
    best_candidate_per_granularity = (
        best_by_candidate.sort_values(["granularity", "mae", "rmse"])
        .groupby("granularity", as_index=False)
        .head(5)
    )
    smoothing_summary = summarize_metric_group(
        mlp_test_comparison,
        ["granularity", "training_smoothing_window"],
        ["mae", "rmse", "r2"],
    )
    transform_summary = summarize_metric_group(
        mlp_test_comparison,
        ["granularity", "transform_name"],
        ["mae", "rmse", "r2"],
    )
    learning_rate_summary = summarize_metric_group(
        mlp_test_comparison,
        ["learning_rate_init"],
        ["mae", "rmse", "r2"],
    )
    selected_table_columns = [
        "granularity",
        "candidate_label",
        "role",
        "transform_name",
        "training_smoothing_window",
        "learning_rate_init",
        "mae",
        "rmse",
        "r2",
    ]

    return "\n".join(
        [
            "# Candidate Selection Report",
            "",
            "## Scope",
            f"- Target variable: `{target_column}`.",
            f"- Review dataset: chronological test block from the `{protocol['splits']['test']:.0%}` holdout split.",
            f"- Forecast horizon used for this review: `{screening_horizon}`.",
            "- This is a chronological test-block candidate review, not random resampling or a separate model-selection split.",
            "- `1step` means one row ahead at each granularity, so raw, 30s, and 1min scores are useful for within-granularity ranking but are not equal real-time forecast horizons.",
            "",
            "## Screening Design",
            "- Stage 0 produced `18` preprocessing candidates: 3 granularities x 3 target transforms x 2 smoothing choices.",
            "- Stage 1 tested those candidates with 4 MLP learning rates, producing `72` training runs.",
            "- Learning rate is reported as supporting evidence only; it is not part of the final dataset candidate identity.",
            "",
            "## Final Candidate Per Granularity",
            dataframe_to_markdown(selected_rows, selected_table_columns),
            "",
            "## Selection Rationale",
            candidate_notes.get(
                "candidate_per_granularity",
                "One candidate is retained per granularity for Stage 2 horizon-impact testing.",
            ),
            "",
            "## Metric Evidence",
            "- The selected combinations keep one preprocessing candidate per granularity so later stages can compare raw, 30s, and 1min behavior without mixing unequal one-step horizons into a single final decision.",
            "- All selected candidates use `standard` scaling, matching the preprocessing recommendation.",
            "- No selected candidate uses train-only smoothing because smoothing worsened the mean one-step metrics for every granularity.",
            "- `30s_d0_smooth_none` is kept as the 30s candidate even though `30s_d1_smooth_none` has a slightly lower MAE, because the level candidate is a simpler near-tie with the same rounded R2 and avoids an extra transformation.",
            "- Learning-rate evidence is used to control later MLP runtime, not to redefine the preprocessing candidates.",
            "",
            "## Best Preprocessing Candidates Per Granularity",
            dataframe_to_markdown(
                best_candidate_per_granularity,
                [
                    "granularity",
                    "candidate_label",
                    "transform_name",
                    "training_smoothing_window",
                    "learning_rate_init",
                    "mae",
                    "rmse",
                    "r2",
                ],
            ),
            "",
            "## Best MLP Runs Per Granularity",
            dataframe_to_markdown(
                best_by_granularity,
                [
                    "granularity",
                    "candidate_label",
                    "transform_name",
                    "training_smoothing_window",
                    "learning_rate_init",
                    "mae",
                    "rmse",
                    "r2",
                ],
            ),
            "",
            "## Smoothing Evidence",
            dataframe_to_markdown(
                smoothing_summary,
                ["granularity", "training_smoothing_window", "mean_mae", "mean_rmse", "mean_r2"],
            ),
            "",
            "## Transform Evidence",
            dataframe_to_markdown(
                transform_summary,
                ["granularity", "transform_name", "mean_mae", "mean_rmse", "mean_r2"],
            ),
            "",
            "## Learning-Rate Evidence",
            dataframe_to_markdown(
                learning_rate_summary,
                ["learning_rate_init", "mean_mae", "mean_rmse", "mean_r2"],
            ),
            "",
            "## Next Stage",
            "- Use the selected combinations as the reduced candidate set for Stage 2 horizon-impact testing.",
            f"- Stage 1 remains a `{screening_horizon}` screening task; the project-objective horizon is `{project_horizon}`. {forecast_horizon_step_summary(project_horizon)}",
            f"- One-step results justify preprocessing and candidate reduction; they should not be presented as the final `{project_horizon}` forecasting result.",
        ]
    )

def build_baseline_candidate_set_markdown(
    target_column: str,
    forecasting_policy: dict[str, Any],
    mlp_test_comparison: pd.DataFrame,
) -> str:
    protocol = forecasting_policy["experimental_protocol"]
    horizon = str(protocol["forecast_horizon"])
    candidate_set = mlp_test_comparison.sort_values(["granularity", "mae", "rmse"]).copy()
    horizon_notes = forecasting_horizon_notes(horizon)
    return "\n".join(
        [
            "# Baseline Candidate Set",
            "",
            "## Scope",
            f"- Target variable: `{target_column}`.",
            f"- Forecast horizon: `{horizon}`.",
            f"- Lookback window: `{protocol['lookback_window']}`.",
            "- Candidates are inherited from Stage 1; this run does not re-select preprocessing candidates.",
            *horizon_notes,
            "",
            "## Candidate Set",
            dataframe_to_markdown(
                candidate_set,
                [
                    "granularity",
                    "candidate_label",
                    "selected_role",
                    "transform_name",
                    "training_smoothing_window",
                    "learning_rate_init",
                    "mae",
                    "rmse",
                    "r2",
                    "horizon_steps",
                    "forecast_output_scale",
                ],
            ),
            "",
            "## Interpretation",
            "- This simple one-hidden-layer MLP is a baseline used to isolate horizon impact.",
            "- Stage 2 compares the same selected candidates at `1step` and at the project `3min` horizon.",
            "- Advanced model selection belongs to Stage 3; these baseline results define the difficulty of the corrected horizon.",
        ]
    )

def build_best_mlp_rows_by_preprocessing_candidate(mlp_test_comparison: pd.DataFrame) -> pd.DataFrame:
    if mlp_test_comparison.empty:
        return mlp_test_comparison.copy()
    sort_columns = ["granularity", "candidate_label", "mae", "rmse", "learning_rate_init"]
    return (
        mlp_test_comparison.sort_values(sort_columns)
        .groupby(["granularity", "candidate_label"], as_index=False)
        .first()
        .sort_values(["granularity", "mae", "rmse", "learning_rate_init"])
        .reset_index(drop=True)
    )

def match_selected_stage1_candidate_rows(
    best_by_candidate: pd.DataFrame,
    selected_config: list[dict[str, Any]],
) -> pd.DataFrame:
    rows = []
    for selected in selected_config:
        mask = (
            (best_by_candidate["granularity"] == selected["granularity"])
            & (best_by_candidate["difference_order"].astype(int) == int(selected["difference_order"]))
            & (best_by_candidate["training_smoothing_window"] == selected["training_smoothing_window"])
        )
        matched = best_by_candidate[mask].copy()
        if matched.empty:
            rows.append(
                {
                    **selected,
                    "candidate_label": "",
                    "learning_rate_init": float("nan"),
                    "mae": float("nan"),
                    "rmse": float("nan"),
                    "r2": float("nan"),
                }
            )
            continue
        row = matched.sort_values(["mae", "rmse", "learning_rate_init"]).iloc[0].to_dict()
        row["role"] = selected.get("role", "")
        rows.append(row)
    return pd.DataFrame(rows)

def top_n_by_group(frame: pd.DataFrame, group_columns: list[str], n_rows: int) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    if "r2" in frame.columns:
        return (
            frame.sort_values(group_columns + ["r2", "rmse", "mae", "model_label"], ascending=[True] * len(group_columns) + [False, True, True, True])
            .groupby(group_columns, as_index=False)
            .head(n_rows)
            .reset_index(drop=True)
        )
    return (
        frame.sort_values(group_columns + ["mae", "rmse", "model_label"])
        .groupby(group_columns, as_index=False)
        .head(n_rows)
        .reset_index(drop=True)
    )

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

def build_model_report_markdown(spec: dict[str, Any]) -> str:
    if spec["model_key"] == "univariate_mlp_target_lags":
        return build_mlp_screening_model_report_markdown(spec)
    if spec["model_key"] in {
        "univariate_arima",
        "univariate_exponential_smoothing",
        "univariate_lstm",
    }:
        return build_stage3_univariate_model_report_markdown(spec)
    if spec["model_key"] in {"multivariate_lstm", "arimax"}:
        return build_stage4_multivariate_model_report_markdown(spec)

    metrics = spec["metrics"]
    metric_columns = ["granularity", "mae", "rmse", "bias", "r2"]
    if "split" in metrics.columns:
        metric_columns = [
            "split",
            "feature_set",
            "granularity",
            "model_variant",
            "mae",
            "rmse",
            "bias",
            "r2",
            "transform_name",
            "training_smoothing_window",
            "learning_rate_init",
            "encoder_dropout",
            "min_steps",
            "max_steps",
            "training_seconds",
        ]
    if "p" in metrics.columns:
        metric_columns = [
            "feature_set",
            "granularity",
            "candidate_label",
            "evaluation_mode",
            "model",
            "p",
            "d",
            "q",
            "mae",
            "rmse",
            "bias",
            "r2",
            "rolling_windows",
            "rolling_horizon_steps",
            "hist_exog_count",
            "forecast_output_scale",
            "fit_seconds",
        ]
    if "smoothing_model_family" in metrics.columns:
        metric_columns = [
            "granularity",
            "candidate_label",
            "evaluation_mode",
            "smoothing_model_family",
            "model",
            "parameter_source",
            "alpha",
            "beta",
            "gamma",
            "phi",
            "mae",
            "rmse",
            "bias",
            "r2",
            "rolling_windows",
            "rolling_horizon_steps",
            "forecast_output_scale",
            "fit_seconds",
        ]

    lines = [
        f"# {spec['model_label']}",
        "",
        "## Scope",
        f"- Target variable: `{spec['target_column']}`.",
        f"- Forecast horizon: `{spec['protocol']['forecast_horizon']}`.",
        f"- Lookback window: `{spec['protocol']['lookback_window']}`.",
        "",
        "## Active Configuration",
        flatten_config_to_markdown_table(spec["config"]),
        "",
        "## Metrics",
        dataframe_to_markdown(metrics, metric_columns),
    ]
    for section in spec["sections"]:
        lines.extend(["", f"## {section['title']}", section["body"]])
    return "\n".join(lines)

def build_stage4_multivariate_model_report_markdown(spec: dict[str, Any]) -> str:
    """Build compact Stage 4 reports focused on feature-set and baseline comparison."""
    metrics = spec["metrics"]
    best = best_stage4_rows_by_feature_set(metrics)
    lines = [
        f"# {spec['model_label']}",
        "",
        "## Scope",
        f"- Target variable: `{spec['target_column']}`.",
        f"- Forecast horizon: `{spec['protocol']['forecast_horizon']}`.",
        f"- Lookback window: `{spec['protocol']['lookback_window']}`.",
        "- Stage 4 carries forward only `1min_d1_smooth_none`, selected after the Stage 3 univariate review.",
        "- `subset_B` contains the selected physical/process variables.",
        "- `subset_C` adds desuperheating control-loop variables to test whether control context improves the 3-minute forecast.",
        "- Narrative tables use R2, RMSE, MAE, and bias. Percentage errors are not used because the target is scaled/differenced.",
        "",
    ]
    if not best.empty:
        lines.extend(
            [
                "## Best Result Per Feature Set",
                dataframe_to_markdown(best, stage4_metric_columns(best)),
                "",
            ]
        )
    for section in spec["sections"]:
        lines.extend([f"## {section['title']}", section["body"], ""])
    return "\n".join(lines).rstrip()

def best_stage4_rows_by_feature_set(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty or "feature_set" not in metrics.columns or "r2" not in metrics.columns:
        return pd.DataFrame()
    scored = metrics[pd.to_numeric(metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        return pd.DataFrame()
    if "model" in scored.columns:
        scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    if scored.empty:
        return pd.DataFrame()
    return (
        scored.sort_values(["feature_set", "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby("feature_set", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

def stage4_metric_columns(frame: pd.DataFrame) -> list[str]:
    columns = [
        "feature_set",
        "base_candidate_label",
        "candidate_label",
        "model",
        "model_variant",
        "p",
        "d",
        "q",
        "hist_exog_count",
        "learning_rate_init",
        "encoder_dropout",
        "mae",
        "rmse",
        "bias",
        "r2",
        "rolling_windows",
        "training_seconds",
        "fit_seconds",
    ]
    return [column for column in columns if column in frame.columns]

def build_stage3_univariate_model_report_markdown(spec: dict[str, Any]) -> str:
    """Build compact Stage 3 univariate model reports focused on final-model evidence."""
    metrics = spec["metrics"]
    lines = [
        f"# {spec['model_label']}",
        "",
        "## Scope",
        f"- Target variable: `{spec['target_column']}`.",
        f"- Forecast horizon: `{spec['protocol']['forecast_horizon']}`.",
        f"- Lookback window: `{spec['protocol']['lookback_window']}`.",
        "- Stage 3 is the advanced univariate model review at the project 3-minute horizon.",
        "- `1min_d1_smooth_none` is the primary candidate after Stage 2 because it had the strongest 3-minute baseline evidence.",
        "- Raw and 30s runs remain supporting exploratory evidence; they do not override the Stage 2 narrowing decision.",
        "- Narrative tables use R2, RMSE, MAE, and bias. Percentage errors are kept out of the report because the target is scaled/differenced.",
        "",
    ]
    primary = best_stage3_rows_by_candidate(metrics)
    if not primary.empty:
        lines.extend(
            [
                "## Best Scored Result Per Candidate",
                dataframe_to_markdown(primary, stage3_metric_columns(primary)),
                "",
            ]
        )
    for section in spec["sections"]:
        lines.extend([f"## {section['title']}", section["body"], ""])
    return "\n".join(lines).rstrip()

def best_stage3_rows_by_candidate(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty or "r2" not in metrics.columns:
        return pd.DataFrame()
    scored = metrics[pd.to_numeric(metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        return pd.DataFrame()
    if "model" in scored.columns:
        scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    if "smoothing_model_family" in scored.columns:
        scored = scored[~scored["smoothing_model_family"].astype(str).eq("persistence")].copy()
    if scored.empty:
        return pd.DataFrame()
    group_column = "candidate_label" if "candidate_label" in scored.columns else "granularity"
    return (
        scored.sort_values([group_column, "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby(group_column, as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

def stage3_metric_columns(frame: pd.DataFrame) -> list[str]:
    columns = [
        "granularity",
        "candidate_label",
        "evaluation_mode",
        "model",
        "model_variant",
        "smoothing_model_family",
        "p",
        "d",
        "q",
        "alpha",
        "beta",
        "encoder_n_layers",
        "decoder_layers",
        "learning_rate_init",
        "mae",
        "rmse",
        "bias",
        "r2",
        "rolling_windows",
        "training_seconds",
        "fit_seconds",
    ]
    return [column for column in columns if column in frame.columns]

def build_mlp_screening_model_report_markdown(spec: dict[str, Any]) -> str:
    metrics = spec["metrics"]
    use_selected_candidates = bool(spec["config"].get("use_selected_candidate_combinations", False))
    if use_selected_candidates:
        return build_mlp_selected_baseline_report_markdown(spec)

    best_by_candidate = build_best_mlp_rows_by_preprocessing_candidate(metrics)
    top_runs = (
        metrics.sort_values(["granularity", "mae", "rmse", "learning_rate_init"])
        .groupby("granularity", as_index=False)
        .head(5)
    )
    smoothing_summary = summarize_metric_group(
        metrics,
        ["granularity", "training_smoothing_window"],
        ["mae", "rmse", "r2"],
    )
    learning_rate_summary = summarize_metric_group(metrics, ["learning_rate_init"], ["mae", "rmse", "r2"])
    return "\n".join(
        [
            f"# {spec['model_label']}",
            "",
            "## Purpose",
            "- This MLP is a screening baseline, not the final forecasting model.",
            "- Its role is to rank preprocessing candidates generated in Stage 0 using a simple target-lag architecture.",
            "- Learning-rate runs are used as robustness evidence around candidate ranking.",
            "",
            "## Scope",
            f"- Target variable: `{spec['target_column']}`.",
            f"- Forecast horizon: `{spec['protocol']['forecast_horizon']}`.",
            f"- Lookback window: `{spec['protocol']['lookback_window']}`.",
            "- Input features: target lags only.",
            "- Architecture: one hidden layer with hidden units matched to the lookback window.",
            "",
            "## Screening Summary",
            f"- Preprocessing candidates evaluated: `{int(best_by_candidate['candidate_label'].nunique())}`.",
            f"- Total MLP training runs evaluated: `{len(metrics)}`.",
            "- Full per-run metrics remain in `tables/forecasting_summary/univariate_mlp_test_comparison.csv`.",
            "",
            "## Top Five MLP Runs Per Granularity",
            dataframe_to_markdown(
                top_runs,
                [
                    "granularity",
                    "candidate_label",
                    "transform_name",
                    "training_smoothing_window",
                    "learning_rate_init",
                    "mae",
                    "rmse",
                    "r2",
                    "training_seconds",
                ],
            ),
            "",
            "## Smoothing Summary",
            dataframe_to_markdown(
                smoothing_summary,
                ["granularity", "training_smoothing_window", "mean_mae", "mean_rmse", "mean_r2"],
            ),
            "",
            "## Learning-Rate Summary",
            dataframe_to_markdown(
                learning_rate_summary,
                ["learning_rate_init", "mean_mae", "mean_rmse", "mean_r2"],
            ),
        ]
    )

def build_mlp_selected_baseline_report_markdown(spec: dict[str, Any]) -> str:
    metrics = spec["metrics"]
    best = best_stage3_rows_by_candidate(metrics)
    model_variants = spec["config"].get("model_variants", [])
    is_advanced_stage3 = any("2_hidden" in str(variant.get("name", "")) for variant in model_variants)
    purpose_lines = (
        [
            "- This Stage 3 MLP report compares advanced target-lag MLP architecture variants at the project 3-minute horizon.",
            "- `1min_d1_smooth_none` is the primary candidate after Stage 2; raw and 30s are supporting exploratory evidence.",
            "- The full MLP run table remains in `tables/forecasting_summary/univariate_mlp_test_comparison.csv`.",
        ]
        if is_advanced_stage3
        else [
            "- This is the selected-candidate baseline MLP, not a broad screening run.",
            "- It uses the Stage 1 candidate set to measure how difficult the active horizon is for a simple neural baseline.",
        ]
    )
    return "\n".join(
        [
            f"# {spec['model_label']}",
            "",
            "## Purpose",
            *purpose_lines,
            "",
            "## Scope",
            f"- Target variable: `{spec['target_column']}`.",
            f"- Forecast horizon: `{spec['protocol']['forecast_horizon']}`.",
            f"- Lookback window: `{spec['protocol']['lookback_window']}`.",
            "- Input features: target lags only.",
            "- Narrative tables use R2, RMSE, MAE, and bias. Percentage errors are not used because the target is scaled/differenced.",
            "",
            "## Best Scored Result Per Candidate",
            dataframe_to_markdown(best, stage3_metric_columns(best)),
        ]
    )
def summarize_best_results(comparison_frame: pd.DataFrame) -> pd.DataFrame:
    if comparison_frame.empty:
        return pd.DataFrame(columns=["split", "granularity", "model_label", "mae", "rmse", "r2", "configuration"])
    if "r2" in comparison_frame.columns:
        ordered = comparison_frame.sort_values(
            ["split", "granularity", "r2", "rmse", "mae", "model_label"],
            ascending=[True, True, False, True, True, True],
        )
    else:
        ordered = comparison_frame.sort_values(["split", "granularity", "mae", "rmse", "model_label"])
    return ordered.groupby(["split", "granularity"], as_index=False).first()[
        ["split", "granularity", "model_label", "mae", "rmse", "r2", "configuration"]
    ]

