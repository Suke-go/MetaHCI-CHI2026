"""Filter persistence intervals to retain significant voids."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple, Optional

import numpy as np


def _persistence_value(birth: float, death: float) -> float:
    if np.isinf(death):
        return float("inf")
    return float(death - birth)


def filter_voids(
    intervals: Iterable[Tuple[float, float]],
    *,
    min_persistence: float,
    top_k: int,
    percentile: Optional[float] = None,
) -> List[Dict[str, float]]:
    """Filter intervals by persistence and return the top-K."""
    records: List[Dict[str, float]] = []
    for birth, death in intervals:
        persistence = _persistence_value(birth, death)
        records.append(
            {
                "birth": float(birth),
                "death": float(death),
                "persistence": persistence,
            }
        )

    finite = [r["persistence"] for r in records if np.isfinite(r["persistence"])]
    threshold = min_persistence
    if percentile is not None and finite:
        threshold = max(threshold, float(np.percentile(finite, percentile)))

    filtered = [r for r in records if r["persistence"] >= threshold]
    filtered.sort(key=lambda r: r["persistence"], reverse=True)

    if top_k:
        filtered = filtered[:top_k]
    return filtered


__all__ = ["filter_voids"]
