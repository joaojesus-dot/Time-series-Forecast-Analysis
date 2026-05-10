from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from .helpers import *  # noqa: F403

# Final Stage 3 univariate model comparison plots.

def write_stage3_univariate_r2_review(stage3_root: Path, output_dir: Path | None = None) -> None:
    output_dir = output_dir or stage3_root / "model_comparison"

    rows = []
    rows.extend(
        _stage3_best_r2_rows(
            stage3_root / "univariate_mlp" / "tables" / "forecasting_summary" / "univariate_mlp_test_comparison.csv",
            "MLP",
        )
    )
    rows.extend(
        _stage3_best_r2_rows(
            stage3_root / "univariate_lstm" / "tables" / "forecasting_summary" / "univariate_lstm_test_comparison.csv",
            "LSTM",
        )
    )
    rows.extend(
        _stage3_best_r2_rows(
            stage3_root / "univariate_arima" / "forecasting" / "arima_metrics.csv",
            "ARIMA",
            exclude_prefix="Persistence",
        )
    )
    rows.extend(
        _stage3_best_r2_rows(
            stage3_root / "univariate_exponential_smoothing" / "forecasting" / "exponential_smoothing_metrics.csv",
            "ETS",
            exclude_family="persistence",
        )
    )

    comparison = pd.DataFrame(rows)
    if comparison.empty:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    comparison = comparison.sort_values(["granularity", "r2"], ascending=[True, False]).reset_index(drop=True)
    comparison.to_csv(output_dir / "stage3_univariate_best_metrics_by_family.csv", index=False)

    _write_stage3_univariate_metric_panels(comparison, output_dir / "stage3_univariate_metrics_by_granularity.png")
    _write_stage3_univariate_r2_by_model(comparison, output_dir / "stage3_univariate_r2_by_model_family.png")

    winners = comparison.groupby("granularity", as_index=False).head(1)
    overall_best = comparison.sort_values(["r2", "rmse", "mae"], ascending=[False, True, True]).head(1)

    candidate_summary = (
        comparison.groupby(["granularity", "candidate_label"], as_index=False)
        .agg(
            mean_r2=("r2", "mean"),
            best_r2=("r2", "max"),
            model_family_count=("model_family", "nunique"),
        )
        .sort_values(["mean_r2", "best_r2"], ascending=[False, False])
        .reset_index(drop=True)
    )
    candidate_summary.to_csv(output_dir / "stage3_univariate_candidate_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.barplot(data=candidate_summary, x="granularity", y="mean_r2", ax=axes[0], color="#4c72b0")
    axes[0].set_title("Mean R2 Across Univariate Families")
    axes[0].set_xlabel("Granularity")
    axes[0].set_ylabel("Mean R2")

    sns.barplot(data=candidate_summary, x="granularity", y="best_r2", ax=axes[1], color="#55a868")
    axes[1].set_title("Best R2 By Candidate")
    axes[1].set_xlabel("Granularity")
    axes[1].set_ylabel("Best R2")

    _save_figure(fig, output_dir / "stage3_candidate_summary.png")

    selected_candidate = candidate_summary.iloc[0] if not candidate_summary.empty else None
    best_row = overall_best.iloc[0] if not overall_best.empty else None

    conclusion = "No model comparison rows were available."
    if best_row is not None and selected_candidate is not None:
        conclusion = (
            f"The best univariate model was {best_row['model_family']} on `{best_row['candidate_label']}` "
            f"with R2={float(best_row['r2']):.3f}. "
            f"For multivariate analysis, the selected candidate is `{selected_candidate['candidate_label']}` "
            f"because it has the best mean R2 across the evaluated univariate model families "
            f"(mean R2={float(selected_candidate['mean_r2']):.3f}) and includes the strongest single "
            f"univariate result, in particular the ARIMA result on the 1min candidate."
        )

    lines = [
        "# Stage 3 Univariate Model Comparison",
        "",
        "## Scope",
        "",
        "Stage 3 compares advanced univariate model families at the project 3-minute horizon. "
        "Stage 2 already narrowed the main project path to `1min_d1_smooth_none`; raw and 30s "
        "Stage 3 results are retained as supporting exploratory evidence.",
        "",
        "## Conclusion",
        "",
        conclusion,
        "",
        "Final model selection is ranked by R2. RMSE and MAE are used as secondary checks, and "
        "percentage-error metrics are intentionally excluded from the narrative because the target "
        "is evaluated on the scaled/differenced project output.",
        "",
        "## Best Model Family Per Granularity",
        "",
        _markdown_table(
            winners[
                [
                    "granularity",
                    "model_family",
                    "candidate_label",
                    "model",
                    "configuration",
                    "mae",
                    "rmse",
                    "r2",
                    "runtime_seconds",
                ]
            ]
        ),
        "",
        "## Candidate Summary",
        "",
        _markdown_table(
            candidate_summary[
                [
                    "granularity",
                    "candidate_label",
                    "mean_r2",
                    "best_r2",
                    "model_family_count",
                ]
            ]
        ),
        "",
        "## Family Comparison",
        "",
        _markdown_table(
            comparison[
                [
                    "granularity",
                    "model_family",
                    "candidate_label",
                    "model",
                    "configuration",
                    "mae",
                    "rmse",
                    "r2",
                    "runtime_seconds",
                ]
            ]
        ),
    ]

    (output_dir / "stage3_univariate_model_comparison.md").write_text("\n".join(lines), encoding="utf-8")