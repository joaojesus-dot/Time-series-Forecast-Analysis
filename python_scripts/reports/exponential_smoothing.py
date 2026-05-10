from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .helpers import *  # noqa: F403

# Exponential-smoothing model report sections.

def build_exponential_smoothing_report_sections(
    metrics: pd.DataFrame,
    top3_parameters: pd.DataFrame,
    forecasting_policy: dict[str, Any],
) -> list[dict[str, str]]:
    """Build explanatory and findings sections for the exponential-smoothing model report."""
    smoothing_config = forecasting_policy.get("univariate", {}).get("exponential_smoothing", {})
    concept_lines = [
        "- Stage 3 exponential smoothing uses `rolling_horizon`: each forecast is made from data available at that forecast origin, then evaluated against the 3-minute target.",
        "- `alpha` controls level adaptation. Higher alpha gives more weight to the newest observation.",
        "- `beta` controls trend adaptation in Holt's method. The manual grid keeps `beta <= alpha` to avoid unstable trend updates.",
        "- Manual SES/Holt grids provide defendable parameter evidence; StatsForecast optimized SES, Holt, and AutoETS are included as reference checks.",
        "- `Persistence_rolling_horizon` is the minimum baseline and predicts the future target as the last available target value.",
    ]
    if "rolling_max_windows_by_granularity" in smoothing_config:
        concept_lines.append(
            "- Rolling window caps: "
            + ", ".join(
                f"`{granularity}`={windows}"
                for granularity, windows in smoothing_config["rolling_max_windows_by_granularity"].items()
            )
            + "."
        )
    sections = [{"title": "Evaluation Concepts", "body": "\n".join(concept_lines)}]
    if metrics.empty or "r2" not in metrics.columns:
        sections.append(
            {
                "title": "Run Findings",
                "body": "No scored exponential-smoothing metrics are available yet. Rerun the official Stage 3 ETS task to populate findings.",
            }
        )
        return sections

    scored = metrics[pd.to_numeric(metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        sections.append(
            {
                "title": "Run Findings",
                "body": "The ETS run completed without scored fits. Check fit status and warning columns before interpreting model quality.",
            }
        )
        return sections
    model_scored = scored[~scored["model"].astype(str).str.startswith("Persistence")].copy()
    final_candidate = model_scored[model_scored["candidate_label"].astype(str).eq("1min_d1_smooth_none")].copy()
    final_best = (
        final_candidate.sort_values(["r2", "rmse", "mae"], ascending=[False, True, True]).head(1)
        if not final_candidate.empty
        else pd.DataFrame()
    )
    best = (
        model_scored.sort_values(["candidate_label", "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby("candidate_label", as_index=False)
        .head(1)
    )
    finding_lines = [
        "### Final Candidate Result",
        "",
        (
            dataframe_to_markdown(
                final_best,
                [
                    "candidate_label",
                    "smoothing_model_family",
                    "model",
                    "parameter_source",
                    "alpha",
                    "beta",
                    "mae",
                    "rmse",
                    "bias",
                    "r2",
                    "rolling_windows",
                    "fit_seconds",
                ],
            )
            if not final_best.empty
            else "_No scored exponential-smoothing row was available for `1min_d1_smooth_none`._"
        ),
        "",
        "### Best Exponential Smoothing Model Per Candidate",
        "",
        dataframe_to_markdown(
            best,
            [
                "candidate_label",
                "smoothing_model_family",
                "model",
                "parameter_source",
                "alpha",
                "beta",
                "mae",
                "rmse",
                "bias",
                "r2",
                "rolling_windows",
                "fit_seconds",
            ],
        ),
        "",
        "### Interpretation",
        "",
        "- ETS is retained as a simple smoothing reference, but it does not beat the best Stage 3 univariate ARIMA on the final 1-minute candidate.",
        "- Because persistence is a strong baseline for this temperature signal, ETS must beat persistence clearly to justify carrying it forward.",
    ]
    if not top3_parameters.empty:
        top3_display = (
            top3_parameters[pd.to_numeric(top3_parameters["r2"], errors="coerce").notna()]
            .sort_values(["candidate_label", "r2", "rmse", "mae"], ascending=[True, False, True, True])
            .groupby("candidate_label", as_index=False)
            .head(3)
            .reset_index(drop=True)
        )
        finding_lines.extend(
            [
                "",
                "### Top 3 Parameter Combinations Per Candidate",
                "",
                dataframe_to_markdown(
                    top3_display,
                    [
                        "candidate_label",
                        "smoothing_model_family",
                        "model",
                        "alpha",
                        "beta",
                        "mae",
                        "rmse",
                        "r2",
                        "fit_seconds",
                    ],
                ),
            ]
        )
    persistence = scored[scored["model"].astype(str).str.startswith("Persistence")].copy()
    if not persistence.empty:
        comparison = pd.concat(
            [
                best.assign(comparison_model="Best exponential smoothing"),
                persistence.assign(comparison_model="Persistence"),
            ],
            ignore_index=True,
        ).sort_values(["candidate_label", "comparison_model"])
        finding_lines.extend(
            [
                "",
                "### Exponential Smoothing Versus Persistence",
                "",
                dataframe_to_markdown(
                    comparison,
                    ["candidate_label", "comparison_model", "model", "mae", "rmse", "r2", "fit_seconds"],
                ),
            ]
        )
    sections.append({"title": "Run Findings", "body": "\n".join(finding_lines)})
    return sections
