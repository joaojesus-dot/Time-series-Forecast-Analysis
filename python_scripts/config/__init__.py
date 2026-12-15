"""Read and validate the JSON configuration for all project stages."""

from pathlib import Path
from typing import TypeVar

import json


CONFIG_DIR = Path(__file__).resolve().parent


ConfigValue = TypeVar("ConfigValue", dict, list)


def read_json_config(filename: str, expected_type: type[ConfigValue]) -> ConfigValue:
    config_path = CONFIG_DIR / filename
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{config_path}:{error.lineno}:{error.colno}: {error.msg}") from error
    if not isinstance(config, expected_type):
        raise ValueError(f"{config_path}: expected a JSON {expected_type.__name__}.")
    return config
