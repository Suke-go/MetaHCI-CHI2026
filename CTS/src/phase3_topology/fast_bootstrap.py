"""Fast Bootstrap with Pre-computed Distance Matrices.

Optimizations:
1. Pre-compute distance matrices once per year
2. Reduced n_bootstrap (default 30)
3. Parallel processing
"""

import json
import logging
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial

try:
    import gudhi
except ImportError:
    gudhi = None

from gensim.models import Word2Vec

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

CACHE_DIR = Path("cache/distance_matrices")

# ============================================================
# Distance Matrix Caching
# ============================================================

def compute_distance_matrix(words: list[str], model: Word2Vec) -> np.ndarray:
    """Compute pairwise angular distance matrix for words."""
    valid_words = [w for w in words if w in model.wv]
    n = len(valid_words)
    
    if n < 2:
        return np.array([])
    
    # Get vectors
    vectors = np.array([model.wv[w] for w in valid_words])
    
    # Normalize
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors_norm = vectors / (norms + 1e-10)
    
    # Cosine similarity matrix
    cos_sim = np.dot(vectors_norm, vectors_norm.T)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    
    # Angular distance (0 to 1)
    dist_matrix = np.arccos(cos_sim) / np.pi
    
    return dist_matrix


def cache_distance_matrix(year: int, topic: str, words: list[str], model: Word2Vec) -> Path:
    """Cache distance matrix for a topic-year combination."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    cache_file = CACHE_DIR / f"{year}_{topic}.npz"
    
    valid_words = [w for w in words if w in model.wv]
    dist_matrix = compute_distance_matrix(valid_words, model)
    
    np.savez_compressed(cache_file, 
                        words=valid_words, 
                        distances=dist_matrix)
    
    return cache_file


def load_cached_distances(year: int, topic: str) -> tuple[list[str], np.ndarray]:
    """Load cached distance matrix."""
    cache_file = CACHE_DIR / f"{year}_{topic}.npz"
    
    if not cache_file.exists():
        return None, None
    
    data = np.load(cache_file, allow_pickle=True)
    return list(data["words"]), data["distances"]


# ============================================================
# Fast Bootstrap
# ============================================================

def extract_h1_from_distance_matrix(
    dist_matrix: np.ndarray,
    words: list[str],
    max_edge_length: float = 0.5,
    persistence_threshold: float = 0.02,
) -> tuple[float, set[str]]:
    """Extract H1 complexity from pre-computed distance matrix."""
    if gudhi is None:
        raise ImportError("gudhi is required for TDA computations")
    
    n = len(words)
    if n < 3:
        return 0.0, set()
    
    # Build Rips complex from distance matrix
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=max_edge_length)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    
    # Get H1 persistence pairs
    pairs = st.persistence_pairs()
    h1_persistences = []
    h1_vertices = set()
    
    for birth_simplex, death_simplex in pairs:
        if len(birth_simplex) == 2:  # H1 (edge births)
            if len(death_simplex) == 0:
                persistence = max_edge_length - st.filtration(birth_simplex)
            else:
                persistence = st.filtration(death_simplex) - st.filtration(birth_simplex)
            
            if persistence >= persistence_threshold:
                h1_persistences.append(persistence)
                for v in birth_simplex:
                    if v < len(words):
                        h1_vertices.add(words[v])
    
    h1_complexity = np.sqrt(np.sum(np.array(h1_persistences) ** 2)) if h1_persistences else 0.0
    
    return h1_complexity, h1_vertices


def bootstrap_sample_from_matrix(
    words: list[str],
    dist_matrix: np.ndarray,
    subsample_ratio: float = 0.8,
    seed: int = None,
) -> tuple[list[str], np.ndarray]:
    """Generate bootstrap sample using pre-computed distances."""
    if seed is not None:
        np.random.seed(seed)
    
    n = len(words)
    sample_size = int(n * subsample_ratio)
    
    # Sample indices
    indices = np.random.choice(n, size=sample_size, replace=True)
    unique_indices = np.unique(indices)
    
    # Extract submatrix
    sample_words = [words[i] for i in unique_indices]
    sample_dist = dist_matrix[np.ix_(unique_indices, unique_indices)]
    
    return sample_words, sample_dist


def _fast_bootstrap_worker(args):
    """Worker for parallel bootstrap."""
    words, dist_matrix, subsample_ratio, seed = args
    
    sample_words, sample_dist = bootstrap_sample_from_matrix(
        words, dist_matrix, subsample_ratio, seed
    )
    
    h1, boundary = extract_h1_from_distance_matrix(sample_dist, sample_words)
    
    return h1, boundary


def run_fast_bootstrap(
    words: list[str],
    dist_matrix: np.ndarray,
    n_bootstrap: int = 30,
    subsample_ratio: float = 0.8,
    seed: int = 42,
    n_workers: int = 4,
) -> dict:
    """Run fast bootstrap using pre-computed distance matrix."""
    
    # Prepare arguments for parallel execution
    args_list = [
        (words, dist_matrix, subsample_ratio, seed + i)
        for i in range(n_bootstrap)
    ]
    
    h1_values = []
    boundary_sets = []
    
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(_fast_bootstrap_worker, args_list))
    
    for h1, boundary in results:
        h1_values.append(h1)
        boundary_sets.append(boundary)
    
    # Compute statistics
    h1_array = np.array(h1_values)
    
    # Jaccard stability
    jaccard_scores = []
    for i in range(len(boundary_sets)):
        for j in range(i + 1, len(boundary_sets)):
            if boundary_sets[i] and boundary_sets[j]:
                intersection = len(boundary_sets[i] & boundary_sets[j])
                union = len(boundary_sets[i] | boundary_sets[j])
                if union > 0:
                    jaccard_scores.append(intersection / union)
    
    # Consensus boundary (words appearing in >50% of samples)
    word_counts = {}
    for bset in boundary_sets:
        for w in bset:
            word_counts[w] = word_counts.get(w, 0) + 1
    
    consensus = [w for w, c in word_counts.items() if c >= n_bootstrap * 0.5]
    
    return {
        "h1_complexity": {
            "mean": float(np.mean(h1_array)),
            "std": float(np.std(h1_array)),
            "ci_low": float(np.percentile(h1_array, 2.5)),
            "ci_high": float(np.percentile(h1_array, 97.5)),
        },
        "gap_stability": {
            "mean_jaccard": float(np.mean(jaccard_scores)) if jaccard_scores else 0.0,
            "std_jaccard": float(np.std(jaccard_scores)) if jaccard_scores else 0.0,
            "consensus_boundary": consensus,
            "top_boundary_words": sorted(word_counts.items(), key=lambda x: -x[1])[:20],
        },
        "n_bootstrap": n_bootstrap,
    }


# ============================================================
# Main Pipeline
# ============================================================

def run_fast_bootstrap_analysis(
    models_dir: Path,
    output_dir: Path,
    year: int,
    n_bootstrap: int = 30,
    topics: list[str] = None,
    n_workers: int = 4,
):
    """Run fast bootstrap analysis for a year."""
    from src.phase3_topology.cluster_words import load_cluster_words
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model_path = models_dir / "slices" / f"{year}.model"
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return
    
    model = Word2Vec.load(str(model_path))
    logger.info(f"Loaded model for year {year}")
    
    # Load cluster words
    cluster_words = load_cluster_words()
    if topics:
        cluster_words = {t: w for t, w in cluster_words.items() if t in topics}
    
    results = {}
    
    for topic, words in cluster_words.items():
        logger.info(f"Processing {topic}...")
        
        # Check cache
        cached_words, cached_dist = load_cached_distances(year, topic)
        
        if cached_words is None:
            # Compute and cache
            logger.info(f"  Computing distance matrix for {topic}...")
            cache_file = cache_distance_matrix(year, topic, words, model)
            cached_words, cached_dist = load_cached_distances(year, topic)
        else:
            logger.info(f"  Using cached distance matrix for {topic}")
        
        if len(cached_words) < 3:
            logger.warning(f"  Skipping {topic}: too few valid words ({len(cached_words)})")
            continue
        
        # Run bootstrap
        result = run_fast_bootstrap(
            cached_words, cached_dist,
            n_bootstrap=n_bootstrap,
            n_workers=n_workers,
        )
        
        results[topic] = result
        logger.info(f"  {topic}: H1={result['h1_complexity']['mean']:.4f}, Jaccard={result['gap_stability']['mean_jaccard']:.3f}")
    
    # Save results
    output_file = output_dir / f"bootstrap_stability_{year}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Saved results to {output_file}")
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Fast Bootstrap Analysis")
    parser.add_argument("--year", type=int, required=True, help="Year to analyze")
    parser.add_argument("--n-bootstrap", type=int, default=30, help="Number of bootstrap samples")
    parser.add_argument("--n-workers", type=int, default=4, help="Number of parallel workers")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/bootstrap_fast"))
    
    args = parser.parse_args()
    
    run_fast_bootstrap_analysis(
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        year=args.year,
        n_bootstrap=args.n_bootstrap,
        n_workers=args.n_workers,
    )


if __name__ == "__main__":
    main()
