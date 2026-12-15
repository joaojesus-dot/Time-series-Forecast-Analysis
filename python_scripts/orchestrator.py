"""Coordinate the selected boiler preprocessing, forecasting, replay or plot task."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if not __package__:
    # VS Code also launches this file directly from the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "python_scripts"

from .preprocessing.boiler import load_forecasting_inputs, run_preprocessing_stage
from .forecasting.artifacts import (
    REPLAY_STAGE_NAME,
    forecasting_output_paths,
    log_step,
    migrate_pre_current_active_artifacts,
    prepare_output_tree,
    resolve_current_stage_output,
    seed_current_story_artifacts,
    write_artifact_index,
    write_run_status,
)
from .config import CONFIG_DIR, read_json_config
from .forecasting.settings import load_forecasting_config
from .plots.refresh import refresh_current_stage_plots
from .forecasting.runs import run_forecasting_stage
from .preprocessing import build_feature_selection
from .replay.stage import run_replay_stage


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run boiler preprocessing, forecasting or replay.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--skip-forecasting", action="store_true")
    parser.add_argument("--replay", action="store_true", help="Run Stage 5 persistence replay from derived data.")
    parser.add_argument(
        "--forecasting-from-derived",
        action="store_true",
        help="Skip preprocessing and load existing data/<dataset>/derived/subset_B_* CSV files for forecasting.",
    )
    parser.add_argument("--forecasting-stage", type=str, default=None)
    parser.add_argument(
        "--forecasting-models",
        type=str,
        default=None,
        help=(
            "Comma-separated univariate model families to run: mlp, arima, ets. "
            "Example: --forecasting-models mlp or --forecasting-models arima,ets."
        ),
    )
    parser.add_argument("--forecasting-smoke-test", action="store_true", help="Apply the small CPU smoke-test profile for MLP.")
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help=(
            "Regenerate plots/review reports from existing current-stage artifacts "
            "without rerunning forecasting models."
        ),
    )
    parser.add_argument(
        "--stage2-compare-plots",
        action="store_true",
        help=(
            "When used with --plots-only, regenerate Stage 2 horizon-impact comparison "
            "plots from existing current Stage 2 baseline artifacts."
        ),
    )
    parser.add_argument(
        "--forecasting-device", choices=("cpu", "gpu", "auto"),
        help="Override the neural accelerator while preserving the configured model grid and training steps.",
    )
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--max-learning-rates", type=int, default=None)
    args = parser.parse_args(argv)
    if args.replay and any((
        args.skip_forecasting, args.forecasting_from_derived, args.forecasting_stage is not None,
        args.forecasting_models is not None, args.forecasting_device is not None, args.forecasting_smoke_test, args.plots_only, args.stage2_compare_plots,
        args.max_candidates is not None, args.max_learning_rates is not None,
    )):
        parser.error("--replay cannot be combined with preprocessing, forecasting or plot-only options.")
    if args.skip_forecasting and args.forecasting_from_derived:
        parser.error("--forecasting-from-derived cannot be combined with --skip-forecasting.")

    if args.plots_only and args.forecasting_smoke_test:
        parser.error("--plots-only cannot be combined with --forecasting-smoke-test.")

    if args.plots_only and args.forecasting_from_derived:
        parser.error("--plots-only does not need --forecasting-from-derived.")
    return args


def main(argv: list[str] | None = None, *, policy: dict | None = None) -> int:
    args = parse_args(argv)
    log_step("Starting orchestrator.")
    dataset_name = "chinese_boiler_dataset"
    dataset_data_dir = args.data_dir / dataset_name
    dataset_output = args.output_dir / dataset_name
    current_output = dataset_output / "current"

    if args.replay:
        stage_output = resolve_current_stage_output(
            current_output, {"active_stage": REPLAY_STAGE_NAME}, skip_forecasting=False,
        )
        run_replay_stage(dataset_data_dir, stage_output)
        write_artifact_index(current_output)
        log_step(f"Finished Stage 5 replay: {stage_output}")
        return 0

    # Resolve the selected stage before choosing which input files and output paths it uses.
    forecasting_config = policy if policy is not None else load_forecasting_config(args)
    stage_output = resolve_current_stage_output(current_output, forecasting_config, args.skip_forecasting)
    output_paths = forecasting_output_paths(stage_output, forecasting_config)
    status_path = current_output / "run_status.txt"

    # This branch can run on a results-only checkout because it returns before loading raw or derived data.
    if args.plots_only:
        current_output.mkdir(parents=True, exist_ok=True)
        write_run_status(status_path, "running plot-only refresh")
        try:
            refresh_current_stage_plots(
                current_output, stage_output, forecasting_config, output_paths.plots, args.stage2_compare_plots,
            )
            write_artifact_index(current_output)
        except Exception as exc:
            write_run_status(status_path, f"failed plot-only refresh: {type(exc).__name__}: {exc}")
            raise
        write_run_status(status_path, "finished plot-only refresh")
        log_step("Finished plot-only refresh.")
        return 0

    family_rows = read_json_config("boiler_family_reduction.json", list)
    preprocessing_filename = "boiler_preprocessing.json"
    preprocessing_config = read_json_config(preprocessing_filename, dict)
    for section in ("granularity_options", "resampling_policy"):
        if not isinstance(preprocessing_config.get(section), dict):
            raise ValueError(f"{CONFIG_DIR / preprocessing_filename}: expected a {section!r} object.")
    feature_selection = build_feature_selection(family_rows)
    resampling_policy = preprocessing_config["resampling_policy"]
    derived_data_dir = dataset_data_dir / "derived"

    # Validate inputs before migrating or cleaning any existing generated files.
    if args.forecasting_from_derived:
        log_step("Loading derived preprocessing artifacts for forecasting.")
        datasets = load_forecasting_inputs(derived_data_dir, forecasting_config, str(resampling_policy["timestamp_column"]))
    else:
        for filename in ("data.csv", "data_AutoReg.csv"):
            source = dataset_data_dir / filename
            if not source.is_file():
                raise FileNotFoundError(f"Stage 0 input is missing: {source}")
        plot_config = read_json_config("boiler_plot_specs.json", dict)

    migrate_pre_current_active_artifacts(dataset_output)
    seed_current_story_artifacts(dataset_output, current_output)
    prepare_output_tree(dataset_output, dataset_data_dir, preserve_forecasting_outputs=True)
    write_artifact_index(current_output)
    protocol = forecasting_config["experimental_protocol"]
    stage_name = forecasting_config.get("active_stage", "default")
    write_run_status(status_path, f"loaded configs; stage={stage_name}; horizon={protocol['forecast_horizon']}")

    # Stage 0 returns the same dataset-key mapping that the derived CSV loader returns.
    if not args.forecasting_from_derived:
        datasets = run_preprocessing_stage(
            dataset_data_dir, current_output / "stage_0_preprocessing", feature_selection,
            preprocessing_config, plot_config, protocol, status_path,
        )
    if args.skip_forecasting:
        log_step("Skipping forecasting stage.")
        write_run_status(status_path, "finished preprocessing only; skipped forecasting")
    else:
        history_root = dataset_output / str(forecasting_config.get("run_tracking", {}).get("history_root", "history"))
        run_forecasting_stage(
            datasets=datasets,
            target_column=str(feature_selection["target_column"]),
            granularity_options=preprocessing_config["granularity_options"],
            resampling_policy=resampling_policy,
            forecasting_config=forecasting_config,
            paths=output_paths,
            derived_data_dir=derived_data_dir,
            history_root=history_root,
            status_path=status_path,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
