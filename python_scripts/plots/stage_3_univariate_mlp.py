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

# Stage 3 MLP-versus-baseline review plots.

def compare_stage3_univariate_mlp_to_baseline(
    baseline_dir: Path,
    advanced_dir: Path,
    output_dir: Path,
) -> None:
    baseline_metrics = _load_stage_mlp_metrics(baseline_dir, "Stage 2 baseline")
    advanced_metrics = _load_stage_mlp_metrics(advanced_dir, "Stage 3 advanced MLP")
    baseline_metrics["comparison_family"] = "Baseline"
    advanced_metrics["comparison_family"] = "Advanced MLP"
    metrics = pd.concat([baseline_metrics, advanced_metrics], ignore_index=True)
    _write_stage3_metric_comparison(metrics, output_dir / "metrics")

    baseline_forecasts = _load_stage_mlp_forecasts(baseline_dir, "Stage 2 baseline")
    advanced_forecasts = _load_stage_mlp_forecasts(advanced_dir, "Stage 3 advanced MLP")
    forecasts = pd.concat([baseline_forecasts, advanced_forecasts], ignore_index=True)
    _write_stage3_forecast_comparison(forecasts, metrics, output_dir / "forecast_windows")
    _write_stage3_error_distribution(forecasts, metrics, output_dir / "error_distribution")
    _write_stage3_mlp_report(metrics, output_dir / "stage3_univariate_mlp_comparison.md")
