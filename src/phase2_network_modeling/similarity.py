"""Similarity/distance helpers for Phase 2."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from embeddings.similarity import compute_similarity_matrix, compute_distance_matrix


def compute_and_save_distance(
    embeddings: np.ndarray,
    *,
    distance_path: Path,
    similarity_path: Optional[Path] = None,
    metric: str = "cosine",
) -> np.ndarray:
    """Compute distance (and optional similarity) matrices and persist."""
    if similarity_path:
        similarity = compute_similarity_matrix(embeddings)
        similarity_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(similarity_path, similarity)
    distance = compute_distance_matrix(embeddings, metric=metric)
    distance_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(distance_path, distance)
    return distance


__all__ = ["compute_and_save_distance"]
