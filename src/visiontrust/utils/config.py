"""Loading of the YAML experiment configuration files in ``configs/``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config file and return it as a nested dictionary.

    Raises:
        ValueError: If the file does not contain a YAML mapping at the top level.
    """
    with Path(path).open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping, got {type(config).__name__}.")
    return config
