"""Identify specific semantic gaps (H1 topological features) in the research landscape.

This script:
1. Loads the TWEC model for a specific year (default: latest).
2. For each topic, computes persistent homology.
3. Identifies the most persistent H1 features (loops).
4. Extracts the words forming the boundary of these loops (Birth Edge and Death Triangle).
5. Outputs the results as "Research Gaps".

Usage:
    python -m src.phase3_topology.identify_gaps --year 2024
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform

# Import existing utilities
try:
    from .compute_features import DEFAULT_TOPIC_SEEDS, expand_topic_cluster
    from .tda_features import TopologyExtractor, angular_distance_matrix
except ImportError:
    # Handle running as script
    from src.phase3_topology.compute_features import DEFAULT_TOPIC_SEEDS, expand_topic_cluster
    from src.phase3_topology.tda_features import TopologyExtractor, angular_distance_matrix

# Check for Gudhi
try:
    import gudhi
    HAS_GUDHI = True
except ImportError:
    HAS_GUDHI = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def find_simplices_for_interval(
    simplex_tree: gudhi.SimplexTree,
    interval: tuple[float, float],
    dimension: int = 1,
    tolerance: float = 1e-6,
) -> dict:
    """Identify simplices corresponding to the birth and death of an interval.
    
    Args:
        simplex_tree: Computed SimplexTree
        interval: (birth, death) tuple
        dimension: Homology dimension
        tolerance: Float comparison tolerance
        
    Returns:
        Dictionary with 'birth_simplex' and 'death_simplex' (lists of vertex indices)
    """
    birth, death = interval
    result = {"birth_simplex": None, "death_simplex": None}
    
    # Iterate through filtration to find matching simplices
    # Note: get_filtration() returns generator of (simplex, filtration_value)
    for simplex, filtration in simplex_tree.get_filtration():
        # Check for Birth Simplex (dimension d)
        if len(simplex) == dimension + 1:
            if abs(filtration - birth) < tolerance:
                result["birth_simplex"] = simplex
        
        # Check for Death Simplex (dimension d+1)
        if len(simplex) == dimension + 2:
            if abs(filtration - death) < tolerance:
                result["death_simplex"] = simplex
                
    return result


def extract_gap_words(
    cluster_words: list[str],
    model: Word2Vec,
    top_k: int = 3,
) -> list[dict]:
    """Extract top gaps for a cluster.
    
    Args:
        cluster_words: List of words in the topic
        model: Word2Vec model
        top_k: Number of gaps to extract
        
    Returns:
        List of gap dictionaries
    """
    if not HAS_GUDHI:
        logger.error("Gudhi not available")
        return []

    # Prepare vectors
    vectors = []
    valid_words = []
    for word in cluster_words:
        if word in model.wv:
            vectors.append(model.wv[word])
            valid_words.append(word)
            
    if len(vectors) < 4:
        return []
        
    points = np.array(vectors)
    
    # Use angular distance (proper metric) instead of cosine distance
    dist_matrix = angular_distance_matrix(points)
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.persistence()
    
    # Get H1 intervals
    h1_intervals = st.persistence_intervals_in_dimension(1)
    
    # Filter finite intervals and sort by persistence (lifetime)
    finite_intervals = [i for i in h1_intervals if np.isfinite(i[1])]
    finite_intervals.sort(key=lambda x: x[1] - x[0], reverse=True)
    
    top_gaps = []
    for i, interval in enumerate(finite_intervals[:top_k]):
        birth, death = interval
        lifetime = death - birth
        
        if lifetime < 0.02:  # Ignore trivial noise (adjusted for angular distance scale)
            continue
            
        simplices = find_simplices_for_interval(st, interval, dimension=1)
        
        gap_info = {
            "rank": i + 1,
            "persistence": float(lifetime),
            "birth": float(birth),
            "death": float(death),
            "boundary_words": [],
            "filling_words": [],
        }
        
        if simplices["birth_simplex"]:
            gap_info["boundary_words"] = [valid_words[idx] for idx in simplices["birth_simplex"]]
        
        if simplices["death_simplex"]:
            gap_info["filling_words"] = [valid_words[idx] for idx in simplices["death_simplex"]]
            
        top_gaps.append(gap_info)
        
    return top_gaps


def run_gap_identification(
    models_dir: Path,
    output_dir: Path,
    year: int,
):
    """Run gap identification pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Compass and Slice Model
    compass_path = models_dir / "compass.model"
    slice_path = models_dir / "slices" / f"{year}.model"
    
    if not compass_path.exists() or not slice_path.exists():
        logger.error(f"Models not found for year {year}")
        return
        
    logger.info("Loading models...")
    compass = Word2Vec.load(str(compass_path))
    model = Word2Vec.load(str(slice_path))
    
    # Expand Topics
    logger.info("Expanding topic clusters...")
    all_gaps = {}
    
    for topic, seeds in DEFAULT_TOPIC_SEEDS.items():
        logger.info(f"Analyzing topic: {topic}")
        cluster = expand_topic_cluster(seeds, compass, topn=40)
        
        gaps = extract_gap_words(cluster, model, top_k=3)
        
        if gaps:
            all_gaps[topic] = gaps
            logger.info(f"  Found {len(gaps)} gaps")
        else:
            logger.info("  No significant gaps found")
            
    # Save Results
    output_path = output_dir / f"gaps_{year}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_gaps, f, indent=2)
        
    logger.info(f"Saved gap analysis to {output_path}")
    
    # Print Summary
    print("\n" + "="*50)
    print(f"RESEARCH GAPS FOR {year}")
    print("="*50)
    
    for topic, gaps in all_gaps.items():
        print(f"\nTopic: {topic.upper()}")
        for gap in gaps:
            boundary = ", ".join(gap['boundary_words'])
            print(f"  Gap {gap['rank']} (Life: {gap['persistence']:.3f})")
            print(f"    Boundary: [{boundary}]") 
            # Note: Boundary words are the 'bottleneck' that connects the cycle at Birth.
            # The actual 'hole' is typically framed by these and other paths.


def main():
    parser = argparse.ArgumentParser(description="Identify research gaps")
    parser.add_argument("--year", type=int, default=2024, help="Year to analyze")
    parser.add_argument("--models", type=Path, default=Path("models"), help="Models directory")
    parser.add_argument("--output", type=Path, default=Path("results/gaps"), help="Output directory")
    
    args = parser.parse_args()
    
    run_gap_identification(args.models, args.output, args.year)


if __name__ == "__main__":
    main()
