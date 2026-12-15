"""JSON command line bridge for the Windows desktop application."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import sys
import traceback
from typing import Any

from ..config import read_json_config
from ..forecasting.experiment import (
    FAMILY_STAGES, MULTIVARIATE, experiment_options, experiment_policy, fixed_experiment_inputs, parameter_options,
)
from ..forecasting.settings import load_forecasting_config
from .data import DATASET, require_inputs, workspace_data

HISTORY = Path(os.environ.get("FORECAST_DESK_HISTORY", Path("outputs") / DATASET / "history" / "desktop"))
LAYOUT = {
    **read_json_config("artifact_layout.json", dict),
    "stage_0_preprocessing": "stage_0_preprocessing",
    "stage_2_horizon_comparison": "stage_2_horizon_impact/comparison",
    "stage_3_univariate_model_comparison": "stage_3_advanced_models/model_comparison",
}
STAGES = {
    "stage_0_preprocessing": "0 · Preprocessing",
    "stage_1_mlp_screening_1step": "1 · MLP screening",
    "stage_2_baseline_1step_top3": "2 · MLP one step ahead",
    "stage_2_baseline_3min_top3": "2 · MLP three minutes ahead",
    "stage_2_horizon_comparison": "2 · Compare forecast horizons",
    "stage_3_univariate_mlp_3min": "3 · MLP",
    "stage_3_univariate_arima_3min": "3 · ARIMA",
    "stage_3_univariate_exponential_smoothing_3min": "3 · ETS",
    "stage_3_univariate_lstm_3min": "3 · Univariate LSTM",
    "stage_3_univariate_model_comparison": "3 · Compare univariate models",
    "stage_4_multivariate_lstm_3min": "4 · Multivariate LSTM",
    "stage_4_arimax_3min": "4 · ARIMAX",
    "stage_4_multivariate_model_comparison": "4 · Compare multivariate models",
    "stage_5_replay": "5 · Boiler persistence replay",
}
COMPARISONS = {
    "stage_2_horizon_comparison": ("stage_2_baseline_1step_top3", "stage_2_baseline_3min_top3"),
    "stage_3_univariate_model_comparison": tuple(stage for stage in FAMILY_STAGES if stage.startswith("stage_3")),
    "stage_4_multivariate_model_comparison": tuple(stage for stage in FAMILY_STAGES if stage.startswith("stage_4")),
}
RESULT_FILES = {family: f"{family}_forecasts.csv" for family in FAMILY_STAGES.values()}


def catalog() -> list[dict]:
    protocol = read_json_config("boiler_forecasting.json", dict)
    defaults = protocol["experimental_protocol"]
    rows = []
    for stage, label in STAGES.items():
        settings = protocol["stages"].get(stage)
        fixed = None
        if settings is not None:
            horizon = settings.get("forecast_horizon", defaults["forecast_horizon"])
            fixed = f"Horizon {horizon} \u00b7 Lookback {defaults['lookback_window']} \u00b7 Historical evaluation"
        rows.append({
            "id": stage, "label": label, "manual": stage in FAMILY_STAGES, "protocol": fixed,
            "dependencies": [{"id": key, "label": STAGES[key]} for key in COMPARISONS.get(stage, ())],
        })
    return rows


def current(run_dir: Path) -> Path:
    return run_dir / "work" / DATASET / "current"


def write_manifest(run_dir: Path, manifest: dict) -> None:
    temporary = run_dir / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(run_dir / "manifest.json")


def read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}.")
    return value


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def stage_data(source: Path, run_dir: Path, stage: str, selection: dict | None) -> tuple[Path, str]:
    dataset = source / DATASET
    output = run_dir / "data" / DATASET
    if stage == "stage_0_preprocessing":
        files = [dataset / filename for filename in ("data.csv", "data_AutoReg.csv")]
    else:
        files = sorted((dataset / "derived").glob("subset_*.csv"))
        if not files:
            raise ValueError("Choose a data folder with derived readings, or run Stage 0 and use its prepared data.")
    hashed = {}
    for path in files:
        relative = path.relative_to(dataset)
        hashed[relative.as_posix()] = file_hash(path)
        # Each run gets its own inputs. The Python pipeline may create a missing derived cadence.
        selected_feature = selection.get("feature_set") if selection else None
        if stage == "stage_5_replay" and path.name != "subset_B_1min.csv":
            continue
        if stage in FAMILY_STAGES and selection:
            if FAMILY_STAGES[stage] not in MULTIVARIATE:
                candidate = selection.get("candidate")
                if isinstance(candidate, str) and path.name not in {
                    "subset_B_raw.csv", f"subset_B_{candidate.split('_', 1)[0]}.csv",
                }:
                    continue
            elif not path.name.startswith(("subset_B_", f"{selected_feature}_")) and path.name != f"{selected_feature}.csv":
                continue
        destination = output / relative
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, destination)
    fingerprint = sha256(json.dumps(hashed, sort_keys=True).encode()).hexdigest()
    return output.parent, fingerprint


def comparison_inputs(run_dir: Path, stage: str, inputs: dict) -> tuple[list[Path], str]:
    required = COMPARISONS[stage]
    if set(inputs) != set(required):
        raise ValueError("Select one completed full-stage execution for each comparison input.")
    directories = []
    fingerprints = set()
    for key in required:
        run_id = inputs[key]
        if not isinstance(run_id, str) or Path(run_id).name != run_id or run_id in (".", ".."):
            raise ValueError("Invalid input execution ID.")
        previous = run_dir.parent / run_id
        if previous.resolve().parent != run_dir.parent:
            raise ValueError("Comparison inputs must be in the local run history.")
        manifest = read_object(previous / "manifest.json")
        if manifest.get("stage") != key or manifest.get("status") != "completed" or manifest.get("selection"):
            raise ValueError(f"Select a completed full-stage execution for {STAGES[key]}.")
        fingerprints.add(manifest.get("dataset_hash"))
        directories.append(current(previous) / LAYOUT[key])
    if len(fingerprints) != 1 or None in fingerprints:
        raise ValueError("Comparison inputs must use the same prepared dataset.")
    return directories, fingerprints.pop()


def generate_comparison(stage: str, inputs: list[Path], run_dir: Path) -> None:
    from ..orchestrator import main as orchestrate
    from ..plots.stage_2_horizon_impact import compare_archived_mlp_stage_runs

    destination = current(run_dir) / LAYOUT[stage]
    if stage == "stage_2_horizon_comparison":
        compare_archived_mlp_stage_runs(inputs[0], "One step", inputs[1], "Three minutes", destination)
        return
    # The existing comparisons look up sibling stages. Copy their inputs into this run's layout.
    for key, source in zip(COMPARISONS[stage], inputs, strict=True):
        target = current(run_dir) / LAYOUT[key] / "forecasting"
        shutil.copytree(source / "forecasting", target, ignore=shutil.ignore_patterns("*.png"))
    orchestrate(["--plots-only", "--forecasting-stage", stage, "--output-dir", str(run_dir / "work")])
    if stage == "stage_4_multivariate_model_comparison":
        plot_stage_4_summary(destination)


def plot_stage_4_summary(destination: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    results = pd.read_csv(destination / "stage4_multivariate_best_metrics.csv")
    figure, axis = plt.subplots(figsize=(7, 4))
    results.pivot(index="feature_set", columns="model_family", values="r2").plot.bar(rot=0, ax=axis)
    axis.set(title="Saved Stage 4 scores · evaluation coverage may differ", ylabel="R²", xlabel="Sensor set")
    figure.tight_layout()
    figure.savefig(destination / "stage4_saved_scores.png", dpi=150)
    plt.close(figure)


def manual_summary(directory: Path, stage: str, policy: dict) -> dict:
    import pandas as pd

    from ..preprocessing.exploration import forecast_metrics

    family = FAMILY_STAGES[stage]
    frame = pd.read_csv(directory / "forecasting" / RESULT_FILES[family], float_precision="round_trip")
    if "model" in frame:
        frame = frame.loc[~frame["model"].str.startswith("Persistence")]
    if "split" in frame:
        frame = frame.loc[frame["split"].eq("test")]
    frame = frame.dropna(subset=["ds", "y", "forecast"]).sort_values("ds")
    if frame.empty or frame["ds"].duplicated().any():
        raise ValueError("The experiment did not yield one scorable forecast for each target time.")
    metrics = forecast_metrics(frame["y"], frame["forecast"])
    return {
        "metrics": {key: metrics[key] if isfinite(metrics[key]) else None for key in ("mae", "rmse", "r2")},
        "observations": len(frame),
        "horizon": policy["experimental_protocol"]["forecast_horizon"],
        "split": "test",
        "scale": frame["forecast_output_scale"].iloc[0],
        "support_hash": sha256(frame[["ds", "y"]].to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
    }


def run(request_path: Path) -> None:
    from ..orchestrator import main as orchestrate, parse_args
    from ..plots.stage_5_replay import render_boiler

    request_path = request_path.resolve(strict=True)
    run_dir = request_path.parent
    if run_dir.parent != HISTORY.resolve() or (run_dir / "manifest.json").exists():
        raise ValueError("The request must be in a new directory within the desktop run history.")
    request = read_object(request_path)
    stage = request.get("stage")
    parameters = request.get("model_parameters")
    selection = request.get("selection") if parameters is None else parameters
    device = request.get("device", "cpu")
    if stage not in STAGES or device not in {"cpu", "gpu", "auto"}:
        raise ValueError("Unknown stage or accelerator.")
    if selection is not None and (stage not in FAMILY_STAGES or not isinstance(selection, dict)):
        raise ValueError("A manual experiment requires a model stage and one configuration.")
    name = request.get("name")
    if name is not None and (not isinstance(name, str) or not name.strip() or len(name.strip()) > 80):
        raise ValueError("Enter a run name between 1 and 80 characters.")
    manifest: dict[str, Any] = {
        "version": 1, "id": run_dir.name, "stage": stage, "label": STAGES[stage], "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(), "device": device, "selection": selection,
        "name": name.strip() if name else None,
        "inputs": request.get("inputs", {}), "artifacts": [],
    }
    write_manifest(run_dir, manifest)
    directory = current(run_dir) / LAYOUT[stage]
    try:
        if stage in COMPARISONS:
            inputs, manifest["dataset_hash"] = comparison_inputs(run_dir, stage, manifest["inputs"])
            generate_comparison(stage, inputs, run_dir)
        else:
            data_source = request.get("data_dir")
            if not isinstance(data_source, str) or not data_source:
                raise ValueError("Choose the data folder before starting.")
            source = Path(data_source).resolve()
            if parameters is not None or stage in {"stage_0_preprocessing", "stage_5_replay"}:
                require_inputs(source, stage)
            model_inputs = fixed_experiment_inputs(stage) if parameters is not None else selection
            data, manifest["dataset_hash"] = stage_data(source, run_dir, stage, model_inputs)
            args = ["--data-dir", str(data), "--output-dir", str(run_dir / "work")]
            if stage == "stage_0_preprocessing":
                orchestrate([*args, "--skip-forecasting"])
                manifest["prepared_data"] = "data"
            elif stage == "stage_5_replay":
                orchestrate([*args, "--replay"])
                render_boiler(directory)
            else:
                args.extend(["--forecasting-stage", stage, "--forecasting-from-derived", "--forecasting-device", device])
                policy = (
                    experiment_policy(
                        stage, selection, data / DATASET / "derived", device, model_parameters=parameters is not None,
                    )
                    if selection is not None else load_forecasting_config(parse_args(args))
                )
                manifest["forecasting_policy"] = policy
                write_manifest(run_dir, manifest)
                orchestrate(args, policy=policy)
                if selection is not None:
                    manifest["summary"] = manual_summary(directory, stage, policy)
        manifest["artifacts"] = [
            path.relative_to(run_dir).as_posix() for path in sorted(directory.rglob("*"))
            if path.is_file() and path.suffix.lower() in {".png", ".md", ".csv", ".xlsx", ".json"}
        ]
        if not any(path.endswith(".png") for path in manifest["artifacts"]):
            raise ValueError("The stage did not produce any charts. Check the execution log.")
        manifest["status"] = "completed"
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_manifest(run_dir, manifest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog")
    for command in ("options", "model-options"):
        options = commands.add_parser(command)
        options.add_argument("stage", choices=FAMILY_STAGES)
        options.add_argument("data_dir", type=Path)
    settings = commands.add_parser("stage-settings")
    settings.add_argument("stage", choices=STAGES)
    settings.add_argument("data_dir", type=Path)
    settings.add_argument("--data-cache", type=Path)
    start = commands.add_parser("run")
    start.add_argument("request", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "catalog":
            print(json.dumps(catalog()))
        elif args.command in {"options", "model-options"}:
            with redirect_stdout(sys.stderr):
                read_options = parameter_options if args.command == "model-options" else experiment_options
                choices = read_options(args.stage, args.data_dir / DATASET / "derived")
            print(json.dumps(choices, allow_nan=False))
        elif args.command == "stage-settings":
            source = workspace_data(args.data_dir, args.stage, args.data_cache)
            with redirect_stdout(sys.stderr):
                choices = parameter_options(args.stage, source / DATASET / "derived") if args.stage in FAMILY_STAGES else []
            print(json.dumps([{"data_dir": str(source), "options": choices}], allow_nan=False))
        else:
            run(args.request)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
