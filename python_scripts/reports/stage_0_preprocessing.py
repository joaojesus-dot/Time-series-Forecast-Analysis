from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from .helpers import dataframe_to_markdown, flatten_config_to_markdown_table

if TYPE_CHECKING:
    if __package__ == "reports":
        from preprocessing import FeatureSelection
    else:
        from ..preprocessing import FeatureSelection

# Stage 0 preprocessing and combined dataset/target overview reports.

def write_documentation_outputs(
    reports_dir: Path,
    repaired_filename: str,
    target_column: str,
    feature_selection: FeatureSelection,
    quality_report: str,
    quality_summary: dict[str, Any],
    resampling_policy: dict[str, Any],
    scaling_method: str,
    scaling_methods: list[str],
    granularity_summary: pd.DataFrame,
    distribution_summary: pd.DataFrame,
    smoothing_summary: pd.DataFrame,
    scaling_summary: pd.DataFrame,
    autocorrelation_summary: pd.DataFrame,
    stationarity_summary: pd.DataFrame,
    correlation_summary: pd.DataFrame,
) -> None:
    """Write the reviewer-facing profiling and preparation reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_files = {
        "dataset_overview.md": build_dataset_overview_markdown(
            quality_report,
            repaired_filename,
            target_column,
            feature_selection,
            distribution_summary,
            granularity_summary,
            autocorrelation_summary,
            stationarity_summary,
            correlation_summary,
        ),
        "data_preparation_report.md": build_data_preparation_markdown(
            quality_summary,
            resampling_policy,
            scaling_method,
            scaling_methods,
            granularity_summary,
            smoothing_summary,
            scaling_summary,
            stationarity_summary,
        ),
    }

    for filename, content in output_files.items():
        (reports_dir / filename).write_text(content, encoding="utf-8")
    stale_target_report = reports_dir / "target_profiling_report.md"
    if stale_target_report.exists():
        stale_target_report.unlink()

def build_dataset_overview_markdown(
    quality_report: str,
    repaired_filename: str,
    target_column: str,
    feature_selection: FeatureSelection,
    distribution_summary: pd.DataFrame,
    granularity_summary: pd.DataFrame,
    autocorrelation_summary: pd.DataFrame,
    stationarity_summary: pd.DataFrame,
    correlation_summary: pd.DataFrame,
) -> str:
    target_raw = distribution_summary[
        (distribution_summary["id_key"] == "subset_B_raw") & (distribution_summary["variable"] == target_column)
    ].iloc[0].to_dict()
    strongest_correlations = (
        correlation_summary.sort_values(["granularity", "abs_correlation"], ascending=[True, False])
        .groupby("granularity", as_index=False)
        .head(5)
    )
    return "\n".join(
        [
            "# Dataset And Target Overview",
            "",
            "## Scope",
            "- Dataset: Chinese boiler process monitoring data.",
            f"- Repaired working dataset: `{repaired_filename}`.",
            f"- Forecast target: `{target_column}`.",
            "- Project objective: 3-minute-ahead temperature forecasting.",
            "",
            "## Reduced Feature Sets",
            f"- Candidate A features: `{len(feature_selection['candidate_a_features'])}`.",
            f"- Candidate B features: `{len(feature_selection['candidate_b_features'])}`.",
            f"- Candidate C features: `{len(feature_selection['candidate_c_features'])}`.",
            "",
            "## Feature-Set Design",
            "- Candidate B is the main reduced physical/process feature set used to prepare the forecasting base datasets.",
            "- Candidate C extends Candidate B with desuperheating control-loop variables.",
            "- Candidate C is intentionally retained for Stage 4 because those control variables may explain short-term corrective action around the target temperature.",
            "- Candidate C is not used during univariate screening because Stages 1-3 test target-history models only.",
            "",
            "## Raw Target Statistics",
            f"- Mean: `{target_raw['mean']:.3f}`.",
            f"- Standard deviation: `{target_raw['std']:.3f}`.",
            f"- Minimum: `{target_raw['min']:.3f}`.",
            f"- Maximum: `{target_raw['max']:.3f}`.",
            "",
            "## Modeling Implications",
            "- The target remains strongly autocorrelated at the 3-minute forecasting horizon, so short-history forecasting is defensible.",
            "- Stationarity tests are diagnostics, not final model-selection rules; Stage 1 still compares level, first-difference, and second-difference candidates empirically.",
            "- Candidate C is retained for Stage 4 because desuperheating control-loop variables may add short-term control context that target history alone cannot provide.",
            "",
            "## Granularity Summary",
            dataframe_to_markdown(granularity_summary, ["id_key", "granularity", "rows", "start_date", "end_date"]),
            "",
            "## Autocorrelation Summary",
            dataframe_to_markdown(
                autocorrelation_summary,
                ["granularity", "frequency", "acf_30s", "acf_1min", "acf_5min", "acf_10min"],
            ),
            "",
            "## Stationarity Summary",
            dataframe_to_markdown(
                stationarity_summary,
                ["granularity", "transform", "adf_pvalue", "kpss_pvalue", "stationary_recommended"],
            ),
            "",
            "## Strongest Target Correlations",
            dataframe_to_markdown(
                strongest_correlations,
                ["granularity", "variable", "correlation", "abs_correlation"],
            ),
            "",
            "## Multivariate Link",
            "- Variables such as steam/load flow, fan state, nearby temperatures, and pressure context are retained because they can explain target movement beyond target history alone.",
            "- Candidate C adds desuperheating control-loop variables to Candidate B, creating the feature-set contrast later used to test whether control context improves forecasting.",
            "- These correlations do not prove causality; they justify feature-set testing later under Stage 4.",
            "",
            "## Data Quality",
            clean_quality_report_markdown(quality_report),
            "",
            "## Stage 0 Decision",
            "- Use the repaired boiler dataset as the single source for every later stage.",
            "- Treat the target as a short-horizon temperature forecasting problem, not a data-cleaning problem.",
            "- Keep Candidate B/C feature sets available for later multivariate analysis, with Candidate C reserved as the control-context extension tested in Stage 4.",
        ]
    )

def build_data_preparation_markdown(
    quality_summary: dict[str, Any],
    resampling_policy: dict[str, Any],
    scaling_method: str,
    scaling_methods: list[str],
    granularity_summary: pd.DataFrame,
    smoothing_summary: pd.DataFrame,
    scaling_summary: pd.DataFrame,
    stationarity_summary: pd.DataFrame,
) -> str:
    aggregation_rows = granularity_summary.copy()
    smoothing_rows = smoothing_summary[smoothing_summary["transform"] == "trailing_rolling_mean"].copy()
    scaling_rows = scaling_summary[scaling_summary["transform"].isin(["scaled_level", "scaled_first_difference"])].copy()
    differencing_rows = stationarity_summary[stationarity_summary["transform"] != "original"].copy()
    scaling_recommendation = build_scaling_recommendation_markdown(scaling_summary, scaling_method)
    smoothing_recommendation = build_smoothing_recommendation_markdown(smoothing_rows)
    candidate_space_markdown = build_stage0_candidate_space_markdown(granularity_summary)
    return "\n".join(
        [
            "# Data Preparation Report",
            "",
            "## Stage 0 Decisions",
            f"- Target scaling: train-only `{scaling_method}` scaling.",
            "- Candidate granularities: raw, 30s, and 1min.",
            "- Candidate transforms: level, first difference, and second difference.",
            "- Candidate smoothing: none or train-only trailing rolling windows.",
            "- Stage 1 receives the preprocessing candidate space and decides empirically which candidate works best.",
            "",
            "## Preparation Sequence",
            "- Missing-value repair.",
            "- Train-fitted target scaling.",
            "- Aggregation to the modeled granularities.",
            "- First- and second-difference candidate generation.",
            "- Train-only smoothing for MLP candidate selection.",
            "",
            "## Missing-Value Repair",
            f"- Missing cells before repair: `{int(quality_summary['missing_cells'])}`.",
            f"- Cells repaired from `data_AutoReg.csv`: `{int(quality_summary['changed_cells'])}`.",
            "- The repaired frame becomes the only source for later transformations and forecasts.",
            "",
            "## Scaling",
            f"- Active scaling method: `{scaling_method}`.",
            f"- Scaling methods compared before forecasting: `{', '.join(scaling_methods)}`.",
            "- Scaling is fitted on train only so test remains unseen during preprocessing.",
            "- A linear scaler is used so fitted forecasts can be converted back to the original target scale.",
            "",
            "## Scaling Recommendation",
            scaling_recommendation,
            "",
            "## Candidate Space Sent To Stage 1",
            candidate_space_markdown,
            "",
            "## Multivariate Feature Sets Prepared For Later Stages",
            "- Stages 1-3 are univariate and use target history only, so Candidate B/C exogenous variables are not part of those model inputs.",
            "- Stage 4 uses the final target candidate `1min_d1_smooth_none` and compares Candidate B against Candidate C.",
            "- Candidate C is the control-context extension: if it improves Stage 4 results, the evidence supports the predictive importance of desuperheating control-loop variables.",
            "",
            "## Resampling Policy",
            flatten_config_to_markdown_table(resampling_policy),
            "",
            "## Smoothing Recommendation",
            smoothing_recommendation,
            "",
            "## Differencing Diagnostics",
            dataframe_to_markdown(
                differencing_rows,
                ["granularity", "transform", "adf_pvalue", "kpss_pvalue", "stationary_recommended"],
            ),
            "",
            "## Supporting Tables",
            "- Full scaling, smoothing, stationarity, autocorrelation, and correlation diagnostics are stored under `tables/pre_forecasting_summary/`.",
            "- The markdown report keeps only the evidence needed to defend the preprocessing choices.",
        ]
    )

def clean_quality_report_markdown(quality_report: str) -> str:
    """Keep the generated quality report as a subsection instead of nesting a second title."""
    lines = []
    for line in quality_report.strip().splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            continue
        lines.append(line)
    return "\n".join(lines).strip()

def build_scaling_recommendation_markdown(scaling_summary: pd.DataFrame, active_scaling_method: str) -> str:
    if scaling_summary.empty:
        return "_No scaling diagnostics available._"

    level_rows = scaling_summary[scaling_summary["transform"] == "scaled_level"].copy()
    first_difference_rows = scaling_summary[scaling_summary["transform"] == "scaled_first_difference"].copy()
    if level_rows.empty:
        return f"- Recommended method: `{active_scaling_method}`."

    minmax_rows = level_rows[level_rows["scaling_method"] == "minmax"]
    standard_rows = level_rows[level_rows["scaling_method"] == "standard"]
    minmax_max = float(minmax_rows["max"].max()) if not minmax_rows.empty else float("nan")
    standard_std = float(standard_rows["std"].mean()) if not standard_rows.empty else float("nan")
    minmax_first_diff_std = (
        float(first_difference_rows[first_difference_rows["scaling_method"] == "minmax"]["std"].mean())
        if not first_difference_rows.empty
        else float("nan")
    )
    standard_first_diff_std = (
        float(first_difference_rows[first_difference_rows["scaling_method"] == "standard"]["std"].mean())
        if not first_difference_rows.empty
        else float("nan")
    )

    return "\n".join(
        [
            f"- Recommended method for the next forecasting run: `{active_scaling_method}`.",
            (
                f"- Train-fitted min-max scaling reaches a test maximum of `{minmax_max:.3f}`, "
                "so future values move outside the nominal `[0, 1]` range."
            ),
            (
                f"- Standard scaling keeps the scaled level near unit variance "
                f"(mean std across granularities `{standard_std:.3f}`), which is a stable input scale for the MLP."
            ),
            (
                f"- Differenced signals are much less compressed with standard scaling "
                f"(mean first-difference std `{standard_first_diff_std:.3f}` vs `{minmax_first_diff_std:.3f}` for min-max), "
                "so the MLP has a stronger learning signal after differencing."
            ),
            "- Both methods are linear and preserve the same temporal shape and skewness; the choice is therefore about numerical conditioning, not changing the signal.",
        ]
    )

def build_smoothing_recommendation_markdown(smoothing_rows: pd.DataFrame) -> str:
    if smoothing_rows.empty:
        return "_No smoothing diagnostics available._"

    rows = smoothing_rows.copy()
    rows["std"] = pd.to_numeric(rows["std"], errors="coerce")
    by_granularity = rows.groupby("granularity", as_index=False)["std"].agg(["min", "max"]).reset_index()
    spread = float((by_granularity["max"] - by_granularity["min"]).max()) if not by_granularity.empty else float("nan")
    return "\n".join(
        [
            "- Smoothing is kept as a candidate preprocessing option, not as a mandatory transformation.",
            f"- Across the tested smoothing windows, the largest within-granularity target-standard-deviation change is about `{spread:.3f}`.",
            "- That small change means smoothing should be judged by Stage 1 forecasting metrics, not assumed to improve the signal.",
        ]
    )

def build_stage0_candidate_space_markdown(granularity_summary: pd.DataFrame) -> str:
    granularity_count = int(granularity_summary["granularity"].nunique()) if "granularity" in granularity_summary else 3
    transform_count = 3
    smoothing_count = 2
    candidate_count = granularity_count * transform_count * smoothing_count
    return "\n".join(
        [
            f"- Base preprocessing candidates before MLP learning-rate expansion: `{candidate_count}`.",
            f"- Calculation: `{granularity_count}` granularities x `{transform_count}` target transforms x `{smoothing_count}` smoothing choices.",
            "- Learning rate is a model hyperparameter, so it belongs to Stage 1 MLP screening rather than Stage 0 preprocessing.",
        ]
    )
