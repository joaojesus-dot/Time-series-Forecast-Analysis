from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

try:
    from models.lstm import write_multivariate_lstm_plots
except ImportError:  # pragma: no cover - package import path
    from ..models.lstm import write_multivariate_lstm_plots


def read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if "ds" in frame.columns:
        frame["ds"] = pd.to_datetime(frame["ds"], errors="coerce")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate Stage 4 LSTM plots from saved CSV artifacts.")
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=Path("outputs/chinese_boiler_dataset/current/stage_4_multivariate_models/multivariate_lstm"),
    )
    parser.add_argument("--config", type=Path, default=Path("python_scripts/config/boiler_forecasting.json"))
    args = parser.parse_args()

    stage_dir = args.stage_dir
    forecasting_dir = stage_dir / "forecasting"
    plots_dir = stage_dir / "plots"
    training_history = read_optional_csv(stage_dir / "training_results" / "multivariate_lstm_training_history.csv")
    forecasts = read_optional_csv(forecasting_dir / "multivariate_lstm_forecasts.csv")
    metrics = read_optional_csv(forecasting_dir / "multivariate_lstm_metrics.csv")

    baseline = {}
    if args.config.exists():
        config = json.loads(args.config.read_text(encoding="utf-8"))
        stage_config = config.get("stages", {}).get("stage_4_multivariate_lstm_3min", {})
        baseline = stage_config.get("multivariate_settings", {}).get("baseline", {})

    write_multivariate_lstm_plots(
        forecasts=forecasts,
        metrics=metrics,
        training_history=training_history,
        baseline=baseline,
        output_dir=plots_dir,
    )
    print(f"Wrote Stage 4 LSTM plots under {plots_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
