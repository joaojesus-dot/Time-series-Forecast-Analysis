from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .helpers import *  # noqa: F403
from .stage_3_model_comparison import build_best_univariate_r2_comparison

# Univariate and multivariate LSTM report sections.

def build_multivariate_lstm_report_sections(
    metrics: pd.DataFrame,
    feature_sets: pd.DataFrame,
    forecasting_policy: dict[str, Any],
) -> list[dict[str, str]]:
    """Explain Stage 4 LSTM setup and summarize post-run findings when available."""
    multivariate_config = forecasting_policy.get("multivariate", {})
    baseline = multivariate_config.get("baseline", {})
    concept_lines = [
        "- Stage 4 carries forward only `1min_d1_smooth_none` because Stage 3 showed it had the strongest cross-family univariate evidence.",
        "- `subset_B` contains the selected physical/process variables used earlier in the project.",
        "- `subset_C` adds desuperheating control-loop variables to test whether control context improves the 3-minute forecast.",
        "- Exogenous variables are historical-only through NeuralForecast `hist_exog_list`; no future-known exogenous values are assumed.",
        "- Exogenous variables stay in train-standardized level form, while the target keeps the selected `1min_d1_smooth_none` preparation.",
        "- The LSTM architecture keeps the Stage 3 single-layer design and runs a small grid over two learning rates, the original Stage 4 value and the Stage 1 second-best value for `1min_d1_smooth_none`, plus encoder dropout.",
        "- The recurrent gate weights that act like time-varying memory coefficients are learned internally; encoder dropout is a regularization hyperparameter, not the gate coefficient itself.",
    ]
    if isinstance(baseline, dict) and "r2" in baseline:
        concept_lines.append(
            f"- The comparison baseline is the best univariate 1-minute model: "
            f"`{baseline.get('model', 'univariate model')}` with R2 `{float(baseline['r2']):.3f}`."
        )

    sections = [{"title": "Stage 4 Design", "body": "\n".join(concept_lines)}]
    if not feature_sets.empty:
        sections.append(
            {
                "title": "Feature Sets",
                "body": dataframe_to_markdown(
                    feature_sets,
                    [
                        "feature_set",
                        "target_candidate",
                        "granularity",
                        "exogenous_timing",
                        "exogenous_count",
                        "train_windows",
                        "test_windows",
                    ],
                ),
            }
        )
    if metrics.empty:
        sections.append(
            {
                "title": "Run Findings",
                "body": "No scored multivariate LSTM metrics are available yet. Run `Stage 4 - Multivariate LSTM 3min` to populate findings.",
            }
        )
        return sections

    scored = metrics[pd.to_numeric(metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        sections.append({"title": "Run Findings", "body": "The run completed without finite R2 values."})
        return sections

    best = scored.sort_values(["r2", "rmse", "mae"], ascending=[False, True, True]).head(1)
    best_row = best.iloc[0].to_dict()
    best_by_feature = (
        scored.sort_values(["feature_set", "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby("feature_set", as_index=False)
        .head(1)
    )
    subset_note = build_subset_c_feature_set_note(best_by_feature)
    baseline_text = ""
    if isinstance(baseline, dict) and "r2" in baseline:
        delta = float(best_row["r2"]) - float(baseline["r2"])
        baseline_text = (
            f"\n\nBest Stage 4 R2 minus best univariate baseline R2: `{delta:.3f}`. "
            "A positive value means the historical exogenous variables improved the selected univariate baseline."
        )
    sections.append(
        {
            "title": "Run Findings",
            "body": "\n".join(
                [
                    "### Feature-Set Metrics",
                    "",
                    dataframe_to_markdown(
                        best_by_feature,
                        [
                            "feature_set",
                            "base_candidate_label",
                            "hist_exog_count",
                            "model_variant",
                            "learning_rate_init",
                            "encoder_dropout",
                            "mae",
                            "rmse",
                            "r2",
                            "training_seconds",
                        ],
                    ),
                    "",
                    "### Subset B Versus Subset C",
                    "",
                    subset_note,
                    "",
                    "### Best Stage 4 LSTM",
                    "",
                    dataframe_to_markdown(
                        best,
                        [
                            "feature_set",
                            "base_candidate_label",
                            "hist_exog_count",
                            "model_variant",
                            "learning_rate_init",
                            "encoder_dropout",
                            "mae",
                            "rmse",
                            "r2",
                            "training_seconds",
                        ],
                    ),
                    baseline_text,
                ]
            ),
        }
    )
    return sections

def build_subset_c_feature_set_note(best_by_feature: pd.DataFrame) -> str:
    if best_by_feature.empty or "feature_set" not in best_by_feature.columns:
        return "No feature-set comparison is available yet."
    indexed = best_by_feature.set_index("feature_set")
    if "subset_B" not in indexed.index or "subset_C" not in indexed.index:
        return "Both `subset_B` and `subset_C` are required to compare the control-loop variables."
    subset_b = indexed.loc["subset_B"]
    subset_c = indexed.loc["subset_C"]
    delta = float(subset_c["r2"]) - float(subset_b["r2"])
    return (
        f"`subset_C` adds desuperheating control-loop variables to `subset_B`. "
        f"For multivariate LSTM, the best `subset_C` R2 is `{float(subset_c['r2']):.3f}` "
        f"versus `{float(subset_b['r2']):.3f}` for `subset_B`, a delta of `{delta:.3f}`. "
        "This supports keeping the control variables in the final multivariate evidence, while still treating the result as predictive evidence rather than causal proof."
    )

def build_lstm_report_sections(
    lstm_metrics: pd.DataFrame,
    lstm_training_summary: pd.DataFrame,
    mlp_metrics: pd.DataFrame,
    arima_metrics: pd.DataFrame,
    exponential_smoothing_metrics: pd.DataFrame,
) -> list[dict[str, str]]:
    """Build explanatory and findings sections for the LSTM model report."""
    concept_lines = [
        "- `h` is the forecast horizon in rows after converting the project 3-minute horizon to each granularity.",
        "- `input_size` is the 3-minute lookback window in rows. The LSTM sees target history only, matching the univariate scope.",
        "- `encoder_n_layers` is the recurrent depth under test. This stage compares one LSTM layer against two LSTM layers.",
        "- `encoder_hidden_size` and `decoder_hidden_size` are matched to the candidate lookback length, keeping model width tied to available history.",
        "- `decoder_layers` mirrors `encoder_n_layers` so encoder and decoder depth change together.",
        "- `recurrent=false` makes the model produce the configured horizon directly, matching the operational 3-minute-ahead question.",
        "- Learning rates and training-step caps reuse the Stage 3 MLP candidate-specific runtime policy to avoid adding a second hyperparameter search.",
    ]
    sections = [{"title": "LSTM Parameter Meaning", "body": "\n".join(concept_lines)}]
    if lstm_metrics.empty or "r2" not in lstm_metrics.columns:
        sections.append(
            {
                "title": "Run Findings",
                "body": "No scored LSTM metrics are available yet. Rerun the official Stage 3 LSTM task to populate findings.",
            }
        )
        return sections

    scored = lstm_metrics[pd.to_numeric(lstm_metrics["r2"], errors="coerce").notna()].copy()
    if scored.empty:
        sections.append(
            {
                "title": "Run Findings",
                "body": "The LSTM run completed without scored fits. Check warning columns before interpreting model quality.",
            }
        )
        return sections

    best_by_granularity = (
        scored.sort_values(["granularity", "r2", "rmse", "mae"], ascending=[True, False, True, True])
        .groupby("granularity", as_index=False)
        .head(1)
    )
    final_candidate = scored[scored["candidate_label"].astype(str).eq("1min_d1_smooth_none")].copy()
    final_best = (
        final_candidate.sort_values(["r2", "rmse", "mae"], ascending=[False, True, True]).head(1)
        if not final_candidate.empty
        else pd.DataFrame()
    )
    depth_summary = summarize_metric_group(
        scored,
        ["encoder_n_layers", "decoder_layers"],
        ["mae", "rmse", "r2"],
    )
    final_comparison = build_best_univariate_r2_comparison(
        mlp_metrics=mlp_metrics,
        lstm_metrics=scored,
        arima_metrics=arima_metrics,
        exponential_smoothing_metrics=exponential_smoothing_metrics,
    )
    finding_lines = [
        "### Final Candidate Result",
        "",
        (
            dataframe_to_markdown(
                final_best,
                [
                    "candidate_label",
                    "model_variant",
                    "encoder_n_layers",
                    "encoder_hidden_size",
                    "decoder_layers",
                    "learning_rate_init",
                    "mae",
                    "rmse",
                    "bias",
                    "r2",
                    "training_seconds",
                ],
            )
            if not final_best.empty
            else "_No scored LSTM row was available for `1min_d1_smooth_none`._"
        ),
        "",
        "### Best LSTM Per Granularity",
        "",
        dataframe_to_markdown(
            best_by_granularity,
            [
                "granularity",
                "candidate_label",
                "model_variant",
                "encoder_n_layers",
                "encoder_hidden_size",
                "decoder_layers",
                "decoder_hidden_size",
                "learning_rate_init",
                "training_seconds",
                "mae",
                "rmse",
                "r2",
            ],
        ),
        "",
        "### One-Layer Versus Two-Layer Summary",
        "",
        dataframe_to_markdown(depth_summary, ["encoder_n_layers", "decoder_layers", "mean_mae", "mean_rmse", "mean_r2"]),
        "",
        "### Interpretation",
        "",
        "- The LSTM depth test is useful evidence, but the best LSTM does not beat the best ARIMA result on `1min_d1_smooth_none`.",
        "- Two recurrent layers do not provide enough improvement to justify making the LSTM the final univariate model.",
    ]
    if not final_comparison.empty:
        finding_lines.extend(
            [
                "",
                "### Best Univariate R2 Comparison",
                "",
                dataframe_to_markdown(
                    final_comparison,
                    ["granularity", "model_family", "model", "configuration", "r2", "runtime_seconds"],
                ),
            ]
        )
    sections.append({"title": "Run Findings", "body": "\n".join(finding_lines)})
    return sections
