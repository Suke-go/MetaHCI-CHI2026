"""Heuristic boundary analysis for detected voids."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def _select_boundary_nodes(
    distance_matrix: np.ndarray,
    epsilon: float,
    max_boundary_size: int,
) -> List[int]:
    adjacency = distance_matrix <= epsilon
    np.fill_diagonal(adjacency, False)
    degrees = adjacency.sum(axis=1)
    order = np.argsort(degrees)[::-1]
    return [int(idx) for idx in order[:max_boundary_size]]


def approximate_void_boundaries(
    distance_matrix: np.ndarray,
    voids: List[Dict[str, float]],
    paper_index: List[Dict],
    *,
    min_boundary_size: int,
    max_boundary_size: int,
) -> List[Dict]:
    """Approximate boundary papers using degree ranking at birth epsilon."""
    results: List[Dict] = []
    for void in voids:
        epsilon = float(void["birth"])
        node_indices = _select_boundary_nodes(distance_matrix, epsilon, max_boundary_size)
        if len(node_indices) < min_boundary_size:
            continue
        boundary_papers = [paper_index[idx] for idx in node_indices]
        results.append(
            {
                "void": void,
                "boundary_papers": boundary_papers,
            }
        )
    return results


__all__ = ["approximate_void_boundaries"]
