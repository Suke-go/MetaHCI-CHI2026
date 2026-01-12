"""Bootstrap stability analysis for H1_Complexity and Gap boundary word sets.

Revised design:
- Gap = boundary word SET (all vertices on representative cycle), not single pair
- Stability = Jaccard coefficient of boundary sets across bootstrap samples
- H1_Complexity = L2 norm of H1 persistence (integration deficit measure)

Usage:
    python -m src.phase3_topology.bootstrap_stability --years 2024 --n-bootstrap 100
"""

import argparse
import json
import logging
import time
import os
from pathlib import Path
from typing import Optional
import networkx as nx

try:
    from .vocabulary import is_concept, assign_layer, Layer
except ImportError:
    from src.phase3_topology.vocabulary import is_concept, assign_layer, Layer

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from gensim.models import Word2Vec

# For parallel processing - default reduced to 4 for memory stability
DEFAULT_N_WORKERS = min(os.cpu_count() or 4, 4)

try:
    import gudhi
    HAS_GUDHI = True
except ImportError:
    HAS_GUDHI = False

try:
    from .compute_features import DEFAULT_TOPIC_SEEDS, expand_topic_cluster
    from .tda_features import angular_distance_matrix
except ImportError:
    from src.phase3_topology.compute_features import DEFAULT_TOPIC_SEEDS, expand_topic_cluster
    from src.phase3_topology.tda_features import angular_distance_matrix

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def extract_representative_cycle(
    points: np.ndarray,
    words: list[str],
    persistence_threshold: float = 0.02,
) -> dict:
    """Extract a representative cycle (length 4-6) using graph analysis.
    
    Strategy:
    1. Compute PH to find the most persistent H1 feature.
    2. Build a graph with edges existing at the feature's birth time.
    3. Search for simple cycles of length 4-6 in this graph.
    4. Prioritize cycles that are "conceptually clean" and minimal.
    
    Args:
        points: Embedding vectors (N x D)
        words: Corresponding words
        
    Returns:
        Dictionary with 'cycle' (list of words), 'length', and 'score'.
    """
    if len(points) < 4:
        return None
        
    # 1. Compute PH
    dist_matrix = angular_distance_matrix(points)
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.persistence()
    
    h1_intervals = st.persistence_intervals_in_dimension(1)
    finite_intervals = [(b, d) for b, d in h1_intervals if np.isfinite(d)]
    
    if not finite_intervals:
        return None
        
    # Sort by lifetime (persistence)
    sorted_intervals = sorted(finite_intervals, key=lambda x: x[1] - x[0], reverse=True)
    best_feature = sorted_intervals[0]
    birth_time = best_feature[0]
    lifetime = best_feature[1] - best_feature[0]
    
    if lifetime < persistence_threshold:
        return None
        
    # 2. Build Graph at Birth Time
    # Edges with length <= birth_time are present
    G = nx.Graph()
    n_points = len(points)
    for i in range(n_points):
        G.add_node(i, word=words[i])
        
    # Add edges (only those close enough to be in the complex)
    # Optimization: Only check lower triangle
    for i in range(n_points):
        for j in range(i + 1, n_points):
            # Angular distance is already in dist_matrix
            d = dist_matrix[i, j]
            if d <= birth_time + 1e-6: # precise tolerance
                G.add_edge(i, j, weight=d)
                
    # 3. Find Cycles (Length 4-6)
    # Using simple_cycles is expensive for directed, but for undirected we can use basis or recursive search
    # Since graph is small (cluster size ~20-50), simple DFS is fine for short cycles
    
    best_cycle = None
    
    # Heuristic: Find fundamental cycles
    try:
        cycles = nx.cycle_basis(G)
        candidates = []
        for path in cycles:
            if 4 <= len(path) <= 6:
                candidates.append(path)
                
        if not candidates:
            # Fallback: try to find any cycle in that range?
            # cycle_basis finds *a* basis, not all. 
            pass
            
        if candidates:
            # Pick the "tightest" cycle (min total weight)
            scored_candidates = []
            for path in candidates:
                weight = sum(G[u][v]['weight'] for u, v in zip(path, path[1:] + path[:1]))
                scored_candidates.append((weight, path))
            
            scored_candidates.sort() # min weight first
            best_cycle_indices = scored_candidates[0][1]
            best_cycle = [words[i] for i in best_cycle_indices]
            
    except Exception as e:
        logger.warning(f"Cycle extraction failed: {e}")
        
    if best_cycle:
        return {
            "cycle": best_cycle,
            "length": len(best_cycle),
            "persistence": lifetime,
            "birth": birth_time
        }
    return None

def extract_h1_boundary_set(
    st: "gudhi.SimplexTree",
    words: list[str],
    persistence_threshold: float = 0.02,
) -> tuple[float, set[str]]:
    # ... (existing content logic is fine for stability calculation)
    # Keep original logic as it is fast for usage inside bootstrap loop
    h1_intervals = st.persistence_intervals_in_dimension(1)
    finite_intervals = [(b, d) for b, d in h1_intervals if np.isfinite(d)]
    
    if not finite_intervals:
        return 0.0, set()
    
    # H1 Complexity: L2 norm of persistences
    persistences = [d - b for b, d in finite_intervals]
    h1_complexity = float(np.sqrt(sum(p**2 for p in persistences)))
    
    # Get all filtration simplices
    filtration_list = list(st.get_filtration())
    
    # Find boundary vertices for top persistent H1 features
    boundary_words = set()
    
    # Sort intervals by persistence (descending)
    sorted_intervals = sorted(finite_intervals, key=lambda x: x[1] - x[0], reverse=True)
    
    # Take top 3 H1 features (or fewer if not available)
    for birth, death in sorted_intervals[:3]:
        lifetime = death - birth
        if lifetime < persistence_threshold:
            continue
        
        # Find edges at birth time
        for simplex, filt_value in filtration_list:
            if len(simplex) == 2 and abs(filt_value - birth) < 1e-6:
                for vertex_idx in simplex:
                    if vertex_idx < len(words):
                        boundary_words.add(words[vertex_idx])
    
    return h1_complexity, boundary_words

def _bootstrap_worker(args: tuple) -> tuple[float, frozenset]:
    """Worker function for parallel bootstrap."""
    iteration_seed, valid_words, vectors_dict, n_sample = args
    
    np.random.seed(iteration_seed)
    indices = np.random.choice(len(valid_words), size=n_sample, replace=False)
    sampled_words = [valid_words[j] for j in indices]
    vectors = np.array([vectors_dict[w] for w in sampled_words])
    
    # Compute PH
    dist_matrix = angular_distance_matrix(vectors)
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.persistence()
    
    # Extract boundary word set
    h1_complexity, boundary_set = extract_h1_boundary_set(st, sampled_words)
    
    return h1_complexity, frozenset(boundary_set)


def jaccard_similarity(set1: set, set2: set) -> float:
    """Compute Jaccard similarity between two sets."""
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0


def run_bootstrap_for_topic(
    cluster_words: list[str],
    model: Word2Vec,
    n_bootstrap: int = 100,
    subsample_ratio: float = 0.8,
    seed: int = 42,
    show_progress: bool = True,
    n_workers: int = DEFAULT_N_WORKERS,
) -> dict:
    """Run bootstrap analysis for a single topic.
    
    Returns:
        Dictionary with:
        - h1_complexity: stats (mean, std, CI)
        - gap_stability: boundary set stability metrics
        - consensus_boundary: words appearing in >50% of samples
    """
    # 1. Strict Layer Filtering: Use only CONCEPT words
    valid_words = [w for w in cluster_words if w in model.wv and is_concept(w)]
    n_sample = int(len(valid_words) * subsample_ratio)
    
    if len(valid_words) < 10:
        return {
            "h1_complexity": {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0},
            "gap_stability": {"mean_jaccard": 0.0, "consensus_boundary": []},
            "representative_loop": None,
            "n_valid_words": len(valid_words),
        }
    
    # Pre-extract vectors
    vectors_dict = {w: model.wv[w].tolist() for w in valid_words}
    
    # Calculate representative cycle on FULL (concept-filtered) data
    # This is the "Graph-Based" Loop Extraction requested by the user
    full_vectors = np.array([model.wv[w] for w in valid_words])
    representative_loop_info = extract_representative_cycle(full_vectors, valid_words)
    
    start_time = time.time()
    h1_samples = []
    boundary_sets = []
    
    if n_workers > 1:
        # Parallel execution
        worker_args = [
            (seed + i, valid_words, vectors_dict, n_sample)
            for i in range(n_bootstrap)
        ]
        
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_bootstrap_worker, args): i 
                       for i, args in enumerate(worker_args)}
            completed = 0
            
            for future in as_completed(futures):
                h1, boundary_set = future.result()
                h1_samples.append(h1)
                boundary_sets.append(boundary_set)
                completed += 1
                
                if show_progress and completed % max(1, n_bootstrap // 4) == 0:
                    elapsed = time.time() - start_time
                    eta = elapsed / completed * (n_bootstrap - completed)
                    logger.info(f"    Progress: {completed}/{n_bootstrap} ({completed/n_bootstrap*100:.0f}%) "
                               f"- Elapsed: {elapsed:.1f}s, ETA: {eta:.1f}s [parallel: {n_workers} workers]")
    else:
        # Sequential fallback
        for i in range(n_bootstrap):
            h1, boundary_set = _bootstrap_worker(
                (seed + i, valid_words, vectors_dict, n_sample)
            )
            h1_samples.append(h1)
            boundary_sets.append(boundary_set)
    
    h1_samples = np.array(h1_samples)
    
    # Compute pairwise Jaccard similarities
    jaccard_scores = []
    for i in range(len(boundary_sets)):
        for j in range(i + 1, len(boundary_sets)):
            jaccard_scores.append(jaccard_similarity(boundary_sets[i], boundary_sets[j]))
    
    mean_jaccard = float(np.mean(jaccard_scores)) if jaccard_scores else 0.0
    
    # Consensus boundary: words appearing in >50% of samples
    word_counts = Counter()
    for bs in boundary_sets:
        word_counts.update(bs)
    
    threshold = n_bootstrap * 0.5
    consensus_boundary = [w for w, c in word_counts.most_common() if c >= threshold]
    
    # Top boundary words by frequency
    top_boundary = word_counts.most_common(10)
    
    return {
        "h1_complexity": {
            "mean": float(np.mean(h1_samples)),
            "std": float(np.std(h1_samples)),
            "ci_low": float(np.percentile(h1_samples, 2.5)),
            "ci_high": float(np.percentile(h1_samples, 97.5)),
            "samples": h1_samples.tolist(),
        },
        "gap_stability": {
            "mean_jaccard": mean_jaccard,
            "consensus_boundary": consensus_boundary,
            "top_boundary_words": [(w, c/n_bootstrap) for w, c in top_boundary],
        },
        "representative_loop": representative_loop_info,
        "n_valid_words": len(valid_words),
        "n_sample": n_sample,
    }



def run_bootstrap_analysis(
    models_dir: Path,
    output_dir: Path,
    year: int,
    n_bootstrap: int = 100,
    topics: Optional[list[str]] = None,
    n_workers: int = DEFAULT_N_WORKERS,
):
    """Run full bootstrap stability analysis."""
    if not HAS_GUDHI:
        logger.error("GUDHI not installed.")
        return
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    compass_path = models_dir / "compass.model"
    slice_path = models_dir / "slices" / f"{year}.model"
    
    if not compass_path.exists() or not slice_path.exists():
        logger.error(f"Models not found for year {year}")
        return
    
    logger.info("=" * 60)
    logger.info(f"BOOTSTRAP STABILITY ANALYSIS - Year {year}")
    logger.info("=" * 60)
    logger.info(f"Parameters: n_bootstrap={n_bootstrap}, n_workers={n_workers}")
    logger.info("")
    
    logger.info("[Phase 1/3] Loading models...")
    compass = Word2Vec.load(str(compass_path))
    model = Word2Vec.load(str(slice_path))
    logger.info(f"  Compass vocabulary: {len(compass.wv)} words")
    logger.info(f"  Slice vocabulary: {len(model.wv)} words")
    
    if topics is None:
        topics = list(DEFAULT_TOPIC_SEEDS.keys())
    
    logger.info("")
    logger.info(f"[Phase 2/3] Running bootstrap ({len(topics)} topics)...")
    
    results = {}
    total_start = time.time()
    
    for idx, topic in enumerate(topics):
        logger.info("")
        logger.info(f"  [{idx+1}/{len(topics)}] Topic: {topic}")
        
        seeds = DEFAULT_TOPIC_SEEDS[topic]
        cluster = expand_topic_cluster(seeds, compass, topn=40)
        
        topic_result = run_bootstrap_for_topic(
            cluster, model,
            n_bootstrap=n_bootstrap,
            show_progress=True,
            n_workers=n_workers,
        )
        
        h1 = topic_result["h1_complexity"]
        gap = topic_result["gap_stability"]
        
        logger.info(f"    H1_Complexity: {h1['mean']:.4f} ± {h1['std']:.4f} "
                   f"(95% CI: [{h1['ci_low']:.4f}, {h1['ci_high']:.4f}])")
        logger.info(f"    Gap Stability (Jaccard): {gap['mean_jaccard']:.3f}")
        logger.info(f"    Consensus Boundary: {gap['consensus_boundary'][:5]}")
        
        results[topic] = topic_result
    
    total_elapsed = time.time() - total_start
    logger.info("")
    logger.info("[Phase 3/3] Saving results...")
    
    # Save summary (without samples)
    output_path = output_dir / f"bootstrap_stability_{year}.json"
    results_summary = {}
    for topic, data in results.items():
        results_summary[topic] = {
            "h1_complexity": {k: v for k, v in data["h1_complexity"].items() if k != "samples"},
            "gap_stability": data["gap_stability"],
            "representative_loop": data.get("representative_loop"),
            "n_valid_words": data["n_valid_words"],
        }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    logger.info(f"  Summary: {output_path}")
    
    # Save full samples
    samples_path = output_dir / f"bootstrap_samples_{year}.json"
    samples_data = {topic: data["h1_complexity"]["samples"] for topic, data in results.items()}
    with open(samples_path, "w", encoding="utf-8") as f:
        json.dump(samples_data, f)
    logger.info(f"  Samples: {samples_path}")
    
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"COMPLETE - Total time: {total_elapsed:.1f}s")
    logger.info("=" * 60)
    
    return results


def parse_years(years_str: str) -> list[int]:
    """Parse year specification."""
    if '-' in years_str and ',' not in years_str:
        start, end = years_str.split('-')
        return list(range(int(start), int(end) + 1))
    elif ',' in years_str:
        return [int(y.strip()) for y in years_str.split(',')]
    else:
        return [int(years_str)]


def main():
    parser = argparse.ArgumentParser(description="Bootstrap stability analysis (revised)")
    parser.add_argument("--year", type=int, default=None, help="Single year")
    parser.add_argument("--years", type=str, default="2024",
                        help="Years: '2024', '1999-2024', or '2020,2021,2022'")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("results/bootstrap_v2"))
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--workers", type=int, default=DEFAULT_N_WORKERS)
    parser.add_argument("--topics", type=str, nargs="*", default=None)
    
    args = parser.parse_args()
    
    if args.year is not None:
        years = [args.year]
    else:
        years = parse_years(args.years)
    
    total_start = time.time()
    logger.info(f"Starting bootstrap analysis for {len(years)} year(s): {years[0]}-{years[-1]}")
    logger.info("")
    
    for year_idx, year in enumerate(years):
        logger.info(f"{'='*60}")
        logger.info(f"YEAR {year} [{year_idx+1}/{len(years)}]")
        logger.info(f"{'='*60}")
        
        run_bootstrap_analysis(
            models_dir=args.models,
            output_dir=args.output,
            year=year,
            n_bootstrap=args.n_bootstrap,
            topics=args.topics,
            n_workers=args.workers,
        )
        logger.info("")
    
    total_elapsed = time.time() - total_start
    logger.info(f"{'='*60}")
    logger.info(f"ALL YEARS COMPLETE - Total time: {total_elapsed/60:.1f} minutes")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
