"""Load YAML configuration files for the TDA pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml


def load_config(path: Path) -> Dict[str, Any]:
    """Load a single YAML config file."""
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must define a mapping: {resolved}")
    return data


def load_configs(
    venues_path: Optional[Path] = None,
    params_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load venue and parameter configs, returning empty dicts if paths are None."""
    venues = load_config(venues_path) if venues_path else {}
    params = load_config(params_path) if params_path else {}
    return venues, params


__all__ = ["load_config", "load_configs"]
