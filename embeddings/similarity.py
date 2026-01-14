"""Semantic similarity utilities for TDA analysis.

This module provides cosine similarity computation functions,
adapted from Pre-Processing/chi_bridge/bridge_calculator.py.
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np


def cosine_similarity(
    emb_p: np.ndarray,
    emb_q: np.ndarray,
) -> float:
    """Compute semantic similarity (cosine) between two paper embeddings.
    
    Args:
        emb_p: First embedding vector
        emb_q: Second embedding vector
    
    Returns:
        Cosine similarity in range [-1, 1] (typically [0, 1] for normalized embeddings)
    
    Used in Step 2.1: Semantic Similarity Network construction.
    """
    norm_p = np.linalg.norm(emb_p)
    norm_q = np.linalg.norm(emb_q)
    if norm_p == 0 or norm_q == 0:
        return 0.0
    return float(np.dot(emb_p, emb_q) / (norm_p * norm_q))


def compute_similarity_matrix(
    embeddings: np.ndarray,
) -> np.ndarray:
    """Compute pairwise cosine similarity matrix for all embeddings.
    
    Args:
        embeddings: [N, D] array of normalized embeddings
    
    Returns:
        [N, N] similarity matrix where S_ij = cosine(emb_i, emb_j)
    """
    # Normalize to ensure proper cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
    normalized = embeddings / norms
    
    # Compute cosine similarity = dot product of normalized vectors
    similarity_matrix = np.dot(normalized, normalized.T)
    
    return similarity_matrix


def similarity_to_distance(similarity: float) -> float:
    """Convert similarity to distance.
    
    Args:
        similarity: Cosine similarity value in [0, 1]
    
    Returns:
        Distance value D = 1 - S
    """
    return 1.0 - max(0.0, min(1.0, similarity))


def compute_distance_matrix(
    embeddings: np.ndarray,
    metric: str = "cosine",
) -> np.ndarray:
    """Compute pairwise distance matrix for embeddings.
    
    Args:
        embeddings: [N, D] array of embeddings
        metric: Distance metric ('cosine' or 'euclidean')
    
    Returns:
        [N, N] distance matrix
    
    This is used for Vietoris-Rips complex construction (Step 2.3).
    """
    if metric == "cosine":
        similarity_matrix = compute_similarity_matrix(embeddings)
        distance_matrix = 1.0 - similarity_matrix
        np.fill_diagonal(distance_matrix, 0.0)
        return distance_matrix
    elif metric == "euclidean":
        # Compute euclidean distances
        from scipy.spatial.distance import pdist, squareform
        distance_matrix = squareform(pdist(embeddings, metric='euclidean'))
        return distance_matrix
    else:
        raise ValueError(f"Unsupported metric: {metric}")


def compute_quantile(values: Union[list, np.ndarray], percentile: float) -> float:
    """Compute percentile threshold.
    
    Args:
        values: List or array of values
        percentile: Percentile (0-100)
    
    Returns:
        Value at the specified percentile
    """
    if isinstance(values, list):
        values = np.array(values)
    if len(values) == 0:
        return 0.0
    return float(np.percentile(values, percentile))






