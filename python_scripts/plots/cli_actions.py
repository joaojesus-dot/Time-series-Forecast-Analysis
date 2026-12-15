from __future__ import annotations

import argparse
from pathlib import Path

from .stage_2_horizon_impact import compare_archived_mlp_stage_runs
from .stage_3_univariate_mlp import compare_stage3_univariate_mlp_to_baseline
from .stage_3_univariate_arima import write_stage3_arima_review
from .stage_3_univariate_exponential_smoothing import write_stage3_exponential_smoothing_review
from .stage_3_model_comparison import write_stage3_univariate_r2_review

def main() -> int:
    parser = argparse.ArgumentParser(description="Plot archived forecasting results.")
    parser.add_argument("--compare-archived-stages", action="store_true")
    parser.add_argument("--compare-stage3-mlp", action="store_true")
    parser.add_argument("--review-stage3-arima", action="store_true")
    parser.add_argument("--review-stage3-ets", action="store_true")
    parser.add_argument("--review-stage3-univariate", action="store_true")
    parser.add_argument("--stage-a-run", type=Path)
    parser.add_argument("--stage-a-label", type=str, default="Stage 2 - 1step baseline MLP")
    parser.add_argument("--stage-b-run", type=Path)
    parser.add_argument("--stage-b-label", type=str, default="Stage 2 - 3min baseline MLP")
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=Path("outputs/chinese_boiler_dataset/current/stage_2_horizon_impact/stage_2_baseline_3min_top3"),
    )
    parser.add_argument(
        "--advanced-dir",
        type=Path,
        default=Path("outputs/chinese_boiler_dataset/current/stage_3_advanced_models/univariate_mlp"),
    )
    parser.add_argument(
        "--arima-stage-dir",
        type=Path,
        default=Path("outputs/chinese_boiler_dataset/current/stage_3_advanced_models/univariate_arima"),
    )
    parser.add_argument(
        "--ets-stage-dir",
        type=Path,
        default=Path("outputs/chinese_boiler_dataset/current/stage_3_advanced_models/univariate_exponential_smoothing"),
    )
    parser.add_argument(
        "--stage3-root",
        type=Path,
        default=Path("outputs/chinese_boiler_dataset/current/stage_3_advanced_models"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    # The Stage 2 comparison takes two explicit archive directories. The Stage 3 commands default to current/.
    if args.compare_archived_stages:
        if args.stage_a_run is None or args.stage_b_run is None:
            parser.error("--stage-a-run and --stage-b-run are required with --compare-archived-stages.")
        output_dir = args.output_dir or Path("outputs/chinese_boiler_dataset/current/stage_2_horizon_impact/comparison")
        compare_archived_mlp_stage_runs(
            args.stage_a_run,
            args.stage_a_label,
            args.stage_b_run,
            args.stage_b_label,
            output_dir,
        )
        return 0
    if args.compare_stage3_mlp:
        output_dir = args.output_dir or Path("outputs/chinese_boiler_dataset/current/stage_3_advanced_models/univariate_mlp/plots/comparison")
        compare_stage3_univariate_mlp_to_baseline(args.baseline_dir, args.advanced_dir, output_dir)
        return 0
    if args.review_stage3_arima:
        write_stage3_arima_review(args.arima_stage_dir, args.output_dir)
        return 0
    if args.review_stage3_ets:
        write_stage3_exponential_smoothing_review(args.ets_stage_dir, args.output_dir)
        return 0
    if args.review_stage3_univariate:
        write_stage3_univariate_r2_review(args.stage3_root, args.output_dir)
        return 0
    parser.error(
        "No plotting action selected. Use --compare-archived-stages, --compare-stage3-mlp, "
        "--review-stage3-arima, --review-stage3-ets, or --review-stage3-univariate."
    )


