"""Load cluster words from topic_clusters.json.

This module provides a simple interface to load the data-driven
topic clusters for use in the bootstrap analysis pipeline.
"""

import json
from pathlib import Path


def load_cluster_words(
    clusters_path: Path = None,
) -> dict[str, list[str]]:
    """Load cluster words from topic_clusters.json.
    
    Args:
        clusters_path: Path to topic_clusters.json. 
                      Defaults to results/topology/topic_clusters.json
    
    Returns:
        Dictionary mapping cluster name to list of words
    """
    if clusters_path is None:
        clusters_path = Path("results/topology/topic_clusters.json")
    
    if not clusters_path.exists():
        raise FileNotFoundError(f"Cluster file not found: {clusters_path}")
    
    with open(clusters_path, "r", encoding="utf-8") as f:
        clusters = json.load(f)
    
    return clusters


def get_cluster_info(
    clusters_path: Path = None,
) -> dict:
    """Load full cluster info including metadata.
    
    Args:
        clusters_path: Path to topic_clusters_data_driven.json.
    
    Returns:
        Full cluster dictionary with metadata
    """
    if clusters_path is None:
        clusters_path = Path("results/topology/topic_clusters_data_driven.json")
    
    if not clusters_path.exists():
        return None
    
    with open(clusters_path, "r", encoding="utf-8") as f:
        return json.load(f)
