"""Data-driven topic clustering using k-means on Word2Vec embeddings.

This script implements Option C: Data-driven clustering with post-hoc labeling.
Instead of manually defining topic seeds, we let the data determine clusters.

Key advantages for CHI submission:
1. Reduces researcher bias ("data says so")
2. Reproducible (same model → same clusters)
3. Objective cluster count selection via Silhouette analysis

Usage:
    uv run python -m src.phase3_topology.data_driven_clustering
    uv run python -m src.phase3_topology.data_driven_clustering --k-range 5 20 --output-dir results/clusters
"""

import argparse
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from collections import Counter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Stopwords and function words to exclude from clustering
# These are common in HCI papers but don't carry topic meaning
try:
    from .vocabulary import Layer, assign_layer
except ImportError:
    from src.phase3_topology.vocabulary import Layer, assign_layer

# Stopwords are now handled by the vocabulary module
# We keep the set here for compatibility if needed, but it should be empty or unused



def is_valid_word(word: str) -> bool:
    """Check if a word is valid content word (not noise or stopword).
    
    Filters out:
    - Words in stopword list
    - Words with trailing/leading punctuation (e.g., "health,", "patients E,")
    - Single characters or very short words
    - Words with special characters (except hyphens)
    - All-uppercase words (likely abbreviations) unless short
    - Words starting with numbers
    
    Args:
        word: Word to check
        
    Returns:
        True if word is valid content word, False otherwise
    """
    # Too short (need at least 3 chars for meaningful terms)
    if len(word) < 3:
        return False
    
    # Normalize for stopword check
    word_lower = word.lower()
    
    # Check against stopwords using Layer logic
    if assign_layer(word) == Layer.STOPWORD:
        return False
    
    # Contains trailing/leading punctuation
    if word != word.strip(".,;:!?\"'()[]{}<>"):
        return False
    
    # Contains special characters (allow hyphens and apostrophes)
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9'-]*$", word):
        return False
    
    # All uppercase and longer than 4 chars (likely noise like "PATIENTS E")
    if word.isupper() and len(word) > 4:
        return False
    
    # Starts with number
    if word[0].isdigit():
        return False
    
    return True


def filter_vocabulary(
    model: Word2Vec,
    min_count: int = 50,
    max_words: int = 5000,
) -> tuple[list[str], np.ndarray]:
    """Filter vocabulary to high-quality words.
    
    Args:
        model: Word2Vec model
        min_count: Minimum word frequency
        max_words: Maximum number of words to keep
        
    Returns:
        Tuple of (word_list, embedding_matrix)
    """
    logger.info("Filtering vocabulary...")
    
    # Get all words with their frequencies
    word_counts = []
    for word in model.wv.index_to_key:
        if is_valid_word(word):
            # Approximate frequency from model (not exact, but proportional)
            # gensim stores words in frequency order
            word_counts.append(word)
    
    # Take top N words (already sorted by frequency in gensim)
    filtered_words = word_counts[:max_words]
    
    logger.info(f"Filtered to {len(filtered_words)} valid words from {len(model.wv)} total")
    
    # Get embedding matrix
    embeddings = np.array([model.wv[word] for word in filtered_words])
    
    return filtered_words, embeddings


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Normalize embeddings to unit length for cosine-like clustering.
    
    Args:
        embeddings: Embedding matrix (N x D)
        
    Returns:
        Normalized embeddings
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
    return embeddings / norms


def run_kmeans_analysis(
    embeddings: np.ndarray,
    k_range: tuple[int, int] = (5, 20),
    n_init: int = 10,
    random_state: int = 42,
) -> dict:
    """Run k-means for multiple k values and compute Silhouette scores.
    
    Args:
        embeddings: Normalized embedding matrix
        k_range: (min_k, max_k) range to try
        n_init: Number of k-means initializations
        random_state: Random seed for reproducibility
        
    Returns:
        Dictionary with results for each k
    """
    min_k, max_k = k_range
    results = {}
    
    logger.info(f"Running k-means analysis for k={min_k} to k={max_k}...")
    
    for k in range(min_k, max_k + 1):
        logger.info(f"  k={k}...")
        
        kmeans = KMeans(
            n_clusters=k,
            n_init=n_init,
            random_state=random_state,
            max_iter=300,
        )
        labels = kmeans.fit_predict(embeddings)
        
        # Compute Silhouette score
        sil_score = silhouette_score(embeddings, labels)
        
        # Compute inertia (within-cluster sum of squares)
        inertia = kmeans.inertia_
        
        results[k] = {
            "silhouette_score": float(sil_score),
            "inertia": float(inertia),
            "labels": labels,
            "centroids": kmeans.cluster_centers_,
        }
        
        logger.info(f"    Silhouette: {sil_score:.4f}, Inertia: {inertia:.2f}")
    
    return results


def find_optimal_k(results: dict) -> int:
    """Find optimal k using Silhouette score.
    
    Args:
        results: Results from run_kmeans_analysis
        
    Returns:
        Optimal k value
    """
    best_k = max(results.keys(), key=lambda k: results[k]["silhouette_score"])
    logger.info(f"Optimal k={best_k} with Silhouette={results[best_k]['silhouette_score']:.4f}")
    return best_k


def extract_cluster_info(
    words: list[str],
    embeddings: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    top_n: int = 10,
) -> dict:
    """Extract information about each cluster.
    
    Args:
        words: List of words
        embeddings: Embedding matrix
        labels: Cluster assignments
        centroids: Cluster centroids
        top_n: Number of representative words per cluster
        
    Returns:
        Dictionary of cluster information
    """
    clusters = {}
    n_clusters = len(centroids)
    
    for cluster_id in range(n_clusters):
        # Get words in this cluster
        mask = labels == cluster_id
        cluster_words = [words[i] for i in range(len(words)) if mask[i]]
        cluster_embeddings = embeddings[mask]
        
        if len(cluster_words) == 0:
            continue
        
        # Find words closest to centroid (representative words)
        centroid = centroids[cluster_id]
        distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
        closest_indices = np.argsort(distances)[:top_n]
        representative_words = [cluster_words[i] for i in closest_indices]
        
        clusters[f"cluster_{cluster_id}"] = {
            "label": None,  # For post-hoc labeling
            "size": len(cluster_words),
            "representative_words": representative_words,
            "words": cluster_words,
        }
    
    return clusters


def save_clustering_results(
    output_dir: Path,
    clusters: dict,
    k: int,
    silhouette: float,
    n_words: int,
    k_analysis: dict,
):
    """Save clustering results to files.
    
    Args:
        output_dir: Output directory
        clusters: Cluster information
        k: Number of clusters
        silhouette: Silhouette score
        n_words: Number of words clustered
        k_analysis: Full k-means analysis results (without labels/centroids)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Main topic clusters file
    topic_clusters = {
        "metadata": {
            "method": "data_driven_kmeans",
            "k": k,
            "silhouette_score": silhouette,
            "n_words_filtered": n_words,
            "timestamp": datetime.now().isoformat(),
            "description": "Data-driven clusters from Word2Vec embeddings using k-means. "
                          "Labels are null and should be assigned post-hoc based on interpretation.",
        },
        "clusters": clusters,
    }
    
    # Save topic clusters
    clusters_path = output_dir / "topic_clusters_data_driven.json"
    with open(clusters_path, "w", encoding="utf-8") as f:
        json.dump(topic_clusters, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved topic clusters to {clusters_path}")
    
    # Save k-analysis summary (for elbow plot)
    k_summary = {
        k_val: {
            "silhouette_score": data["silhouette_score"],
            "inertia": data["inertia"],
        }
        for k_val, data in k_analysis.items()
    }
    
    k_analysis_path = output_dir / "k_analysis.json"
    with open(k_analysis_path, "w", encoding="utf-8") as f:
        json.dump(k_summary, f, indent=2)
    logger.info(f"Saved k-analysis to {k_analysis_path}")
    
    # Save simplified format for compatibility with existing pipeline
    # This extracts just the word lists for each cluster
    simple_clusters = {
        cluster_name: info["words"]
        for cluster_name, info in clusters.items()
    }
    
    simple_path = output_dir / "topic_clusters.json"
    with open(simple_path, "w", encoding="utf-8") as f:
        json.dump(simple_clusters, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved simplified clusters to {simple_path}")


def print_cluster_summary(clusters: dict):
    """Print summary of clusters for manual review."""
    print("\n" + "=" * 70)
    print("CLUSTER SUMMARY")
    print("=" * 70)
    
    sorted_clusters = sorted(
        clusters.items(),
        key=lambda x: x[1]["size"],
        reverse=True
    )
    
    for cluster_name, info in sorted_clusters:
        print(f"\n{cluster_name} (size: {info['size']})")
        print(f"  Representative words: {', '.join(info['representative_words'])}")


def run_clustering_pipeline(
    models_dir: Path,
    output_dir: Path,
    k_range: tuple[int, int] = (5, 20),
    max_words: int = 5000,
):
    """Run the full data-driven clustering pipeline.
    
    Args:
        models_dir: Directory containing TWEC models
        output_dir: Directory to save clustering results
        k_range: (min_k, max_k) range for k-means
        max_words: Maximum vocabulary size
    """
    # Load Compass model
    compass_path = models_dir / "compass.model"
    if not compass_path.exists():
        raise FileNotFoundError(f"Compass model not found: {compass_path}")
    
    logger.info("Loading Compass model...")
    model = Word2Vec.load(str(compass_path))
    
    # Filter vocabulary
    words, embeddings = filter_vocabulary(model, max_words=max_words)
    
    # Normalize for cosine-like clustering
    normalized = normalize_embeddings(embeddings)
    
    # Run k-means analysis
    k_results = run_kmeans_analysis(normalized, k_range=k_range)
    
    # Find optimal k
    optimal_k = find_optimal_k(k_results)
    
    # Extract cluster information for optimal k
    best_result = k_results[optimal_k]
    clusters = extract_cluster_info(
        words=words,
        embeddings=normalized,
        labels=best_result["labels"],
        centroids=best_result["centroids"],
        top_n=10,
    )
    
    # Save results
    save_clustering_results(
        output_dir=output_dir,
        clusters=clusters,
        k=optimal_k,
        silhouette=best_result["silhouette_score"],
        n_words=len(words),
        k_analysis=k_results,
    )
    
    # Print summary
    print_cluster_summary(clusters)
    
    # Print k-analysis summary
    print("\n" + "=" * 70)
    print("K-MEANS ANALYSIS SUMMARY")
    print("=" * 70)
    print(f"{'k':>4} | {'Silhouette':>12} | {'Inertia':>12}")
    print("-" * 35)
    for k_val in sorted(k_results.keys()):
        data = k_results[k_val]
        marker = " *" if k_val == optimal_k else ""
        print(f"{k_val:>4} | {data['silhouette_score']:>12.4f} | {data['inertia']:>12.2f}{marker}")
    print("\n* = optimal k based on Silhouette score")
    
    return clusters


def main():
    parser = argparse.ArgumentParser(
        description="Data-driven topic clustering using k-means on Word2Vec embeddings"
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=Path("models"),
        help="Directory containing TWEC models",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/topology"),
        help="Directory to save clustering results",
    )
    parser.add_argument(
        "--k-range",
        type=int,
        nargs=2,
        default=[5, 20],
        help="Range of k values to try (min max)",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=5000,
        help="Maximum vocabulary size to cluster",
    )
    
    args = parser.parse_args()
    
    run_clustering_pipeline(
        models_dir=args.models,
        output_dir=args.output_dir,
        k_range=tuple(args.k_range),
        max_words=args.max_words,
    )


if __name__ == "__main__":
    main()
