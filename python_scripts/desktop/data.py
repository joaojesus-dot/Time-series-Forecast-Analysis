"""Resolve desktop inputs, including a Git-backed cache for sparse checkouts."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ..forecasting.experiment import FAMILY_STAGES, MULTIVARIATE

DATASET = "chinese_boiler_dataset"
RAW_FILES = ("data.csv", "data_AutoReg.csv")
ONE_MINUTE = "derived/subset_B_1min.csv"
UNIVARIATE_INPUTS = (ONE_MINUTE, "derived/subset_B_raw.csv")
MULTIVARIATE_INPUT = "derived/subset_C.csv"
TRACKED_INPUTS = (*RAW_FILES, *UNIVARIATE_INPUTS, MULTIVARIATE_INPUT,
                  "derived/subset_B.csv", "derived/subset_B_30s.csv")


def missing_inputs(source: Path, stage: str) -> list[str]:
    if stage == "stage_0_preprocessing":
        files = RAW_FILES
    elif stage == "stage_5_replay":
        files = (ONE_MINUTE,)
    elif FAMILY_STAGES.get(stage) in MULTIVARIATE:
        files = (*UNIVARIATE_INPUTS, MULTIVARIATE_INPUT)
    else:
        files = UNIVARIATE_INPUTS
    return [file for file in files if not (source / DATASET / file).is_file()]


def require_inputs(source: Path, stage: str) -> None:
    missing = missing_inputs(source, stage)
    if missing:
        raise ValueError(f"Boiler data are missing from {source}: {', '.join(missing)}.")


def git_output(*args: str) -> str:
    return subprocess.check_output(
        ("git", *args), stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).strip()


def workspace_data(source: Path, stage: str, cache: Path | None) -> Path:
    if not missing_inputs(source, stage) or cache is None:
        require_inputs(source, stage)
        return source.resolve()

    try:
        # Use the tracked data from this checkout. Only input CSVs enter the ignored cache.
        tree = git_output("rev-parse", "--verify", f"HEAD:data/{DATASET}")
        destination = cache / tree
        if not destination.is_dir():
            paths = git_output("ls-tree", "-r", "--name-only", tree, "--", *TRACKED_INPUTS).splitlines()
            if not paths:
                raise ValueError("This checkout does not contain the tracked boiler data.")
            cache.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=cache) as folder:
                staging = Path(folder)
                archive = staging / "inputs.zip"
                git_output("archive", "--format=zip", "-0", f"--output={archive}", tree, "--", *paths)
                prepared = staging / "data"
                with ZipFile(archive) as inputs:
                    inputs.extractall(prepared / DATASET)
                require_inputs(prepared, stage)
                try:
                    prepared.rename(destination)
                except OSError:
                    if not destination.is_dir():
                        raise
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Could not recover tracked boiler data for {source}.") from error

    require_inputs(destination, stage)
    return destination.resolve()
