"""Persistent homology computation using Gudhi."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

try:
    import gudhi
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError("Gudhi is required for persistent homology. Install with: pip install gudhi") from exc


def recommend_max_epsilon(distance_matrix: np.ndarray, quantile: float = 0.95) -> float:
    """Recommend a max epsilon using a distance quantile."""
    if distance_matrix.size == 0:
        return 1.0
    n = distance_matrix.shape[0]
    if n < 2:
        return 1.0
    distances = distance_matrix[np.triu_indices(n, 1)]
    distances = distances[distances > 0]
    if distances.size == 0:
        return 1.0
    return float(np.quantile(distances, quantile))


def recommend_max_epsilon_for_avg_degree(
    distance_matrix: np.ndarray, target_avg_degree: float
) -> float:
    """Recommend a max epsilon so the average degree approximates target_avg_degree."""
    if distance_matrix.size == 0:
        return 1.0
    n = distance_matrix.shape[0]
    if n < 2:
        return 1.0
    max_degree = n - 1
    if max_degree <= 0:
        return 1.0
    target = max(float(target_avg_degree), 0.0)
    if target > max_degree:
        target = float(max_degree)
    p = target / max_degree
    distances = distance_matrix[np.triu_indices(n, 1)]
    if distances.size == 0:
        return 1.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return float(np.max(distances))
    epsilon = float(np.quantile(distances, p))
    if epsilon <= 0.0:
        positive = distances[distances > 0]
        if positive.size:
            epsilon = float(np.quantile(positive, p))
    return epsilon


def compute_persistence(
    distance_matrix: np.ndarray,
    *,
    max_dimension: int,
    max_edge_length: float,
) -> Dict[str, object]:
    """Compute persistence intervals for a distance matrix."""
    rips_complex = gudhi.RipsComplex(
        distance_matrix=distance_matrix,
        max_edge_length=max_edge_length,
    )
    simplex_tree = rips_complex.create_simplex_tree(max_dimension=max_dimension)
    persistence = simplex_tree.persistence()

    intervals_by_dim: Dict[int, List[Tuple[float, float]]] = {}
    for dim in range(max_dimension + 1):
        intervals = simplex_tree.persistence_intervals_in_dimension(dim)
        intervals_by_dim[dim] = [(float(b), float(d)) for b, d in intervals]

    return {
        "simplex_tree": simplex_tree,
        "persistence": persistence,
        "intervals_by_dim": intervals_by_dim,
        "num_simplices": simplex_tree.num_simplices(),
    }


__all__ = [
    "compute_persistence",
    "recommend_max_epsilon",
    "recommend_max_epsilon_for_avg_degree",
]
