"""Resolve OpenAlex Source IDs for configured venues."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests
import yaml

from utils.config_loader import load_config

OPENALEX_SOURCES_URL = "https://api.openalex.org/sources"
DEFAULT_TIMEOUT = 30
DEFAULT_DELAY = 1.0


def _build_user_agent() -> str:
    base = "WISSpectrrumTDA/0.1"
    email = os.getenv("OPENALEX_EMAIL")
    if email:
        return f"{base} (mailto:{email})"
    return base


def _default_headers() -> Dict[str, str]:
    return {"User-Agent": _build_user_agent()}


def _score_source(source: Dict[str, Any], venue_config: Dict[str, Any]) -> int:
    display_name = (source.get("display_name") or "").lower()
    full_name = (venue_config.get("full_name") or "").lower()
    acronym = (venue_config.get("acronym") or "").lower()
    score = 0
    if source.get("type") == "conference":
        score += 3
    if full_name and full_name in display_name:
        score += 3
    if acronym and acronym in display_name:
        score += 2
    if any(term in display_name for term in ("conference", "symposium", "workshop")):
        score += 1
    return score


def _pick_best_source(
    results: Iterable[Dict[str, Any]], venue_config: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = list(results)
    if not candidates:
        return None
    scored = sorted(candidates, key=lambda item: _score_source(item, venue_config), reverse=True)
    best = scored[0]
    return best


def resolve_source_id(
    venue_config: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    delay: float = DEFAULT_DELAY,
) -> Optional[str]:
    """Resolve a single venue to an OpenAlex source ID."""
    headers = headers or _default_headers()
    queries = venue_config.get("search_queries") or []
    if not queries:
        return None

    for query in queries:
        params = {"search": query, "per-page": 25}
        response = requests.get(OPENALEX_SOURCES_URL, params=params, headers=headers, timeout=timeout)
        response.raise_for_status()
        payload = response.json() or {}
        results = payload.get("results") or []
        best = _pick_best_source(results, venue_config)
        if best and best.get("id"):
            return str(best["id"])
        time.sleep(max(0.0, delay))
    return None


def load_source_overrides(path: Optional[Path]) -> Dict[str, str]:
    """Load manual source ID overrides from YAML or JSON if the file exists."""
    if not path:
        return {}
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        return {}
    if resolved.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    else:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Source overrides must be a mapping: {resolved}")
    return {str(key): str(value) for key, value in data.items()}


def resolve_source_ids(
    config: Dict[str, Any],
    *,
    cache: bool = True,
    cache_path: Optional[Path] = None,
    overrides_path: Optional[Path] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Resolve all venue source IDs from a loaded config."""
    venues = config.get("venues") or {}
    cache_path = cache_path or Path("data") / "metadata" / "source_ids.json"
    cache_path = cache_path.expanduser().resolve()
    overrides = load_source_overrides(overrides_path)

    cached: Dict[str, str] = {}
    if cache and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(cached, dict):
            cached = {}

    resolved = dict(cached)
    resolved.update(overrides)
    missing = [key for key in venues.keys() if key not in resolved]
    if not missing:
        return resolved

    headers = headers or _default_headers()
    for venue_key in missing:
        venue_config = venues.get(venue_key, {})
        source_id = resolve_source_id(venue_config, headers=headers)
        if source_id:
            resolved[venue_key] = source_id

    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    return resolved


def resolve_all_source_ids(
    config_path: Path,
    *,
    cache: bool = True,
    overrides_path: Optional[Path] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Load venue config and resolve all source IDs."""
    config = load_config(config_path)
    return resolve_source_ids(
        config,
        cache=cache,
        headers=headers,
        overrides_path=overrides_path,
    )


__all__ = [
    "resolve_source_id",
    "resolve_source_ids",
    "resolve_all_source_ids",
    "load_source_overrides",
]
