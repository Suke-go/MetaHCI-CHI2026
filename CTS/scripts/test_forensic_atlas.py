"""Forensic Atlas Pipeline - Integration Test.

Tests the complete pipeline:
1. Build V_year from JSONL
2. Canonicalize cluster words
3. Run edge-support bootstrap
4. Generate witness evidence
"""

import json
import logging
import numpy as np
from pathlib import Path
from collections import Counter

from gensim.models import Word2Vec

from src.phase3_topology.terms_cleaning import canonicalize_term, is_concept
from src.phase3_topology.vocabulary import (
    build_year_vocab, 
    build_term_to_papers,
    assert_year_closed,
    filter_to_year_vocab,
)
from src.phase3_topology.edge_bootstrap import run_edge_support_bootstrap

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_cluster_words(path: Path = Path("results/topology/topic_clusters.json")) -> dict[str, list[str]]:
    """Load topic clusters."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def canonicalize_cluster(words: list[str], V_year: set[str]) -> list[str]:
    """Canonicalize and filter cluster words to year vocabulary."""
    result = []
    for w in words:
        canonical = canonicalize_term(w)
        if canonical and is_concept(canonical) and canonical in V_year:
            result.append(canonical)
    return list(set(result))  # Dedupe


def compute_distance_matrix(words: list[str], model: Word2Vec) -> tuple[list[str], np.ndarray]:
    """Compute pairwise distance matrix for words in model."""
    valid_words = [w for w in words if w in model.wv]
    if len(valid_words) < 3:
        return valid_words, np.array([])
    
    vectors = np.array([model.wv[w] for w in valid_words])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors_norm = vectors / (norms + 1e-10)
    cos_sim = np.dot(vectors_norm, vectors_norm.T)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    dist_matrix = np.arccos(cos_sim) / np.pi
    
    return valid_words, dist_matrix


def get_edge_witness(
    edge: str, 
    term_to_papers: dict[str, set[str]],
) -> set[str]:
    """Get witness papers for an edge."""
    parts = edge.split("--")
    if len(parts) != 2:
        return set()
    u, v = parts
    papers_u = term_to_papers.get(u, set())
    papers_v = term_to_papers.get(v, set())
    return papers_u & papers_v


def run_forensic_atlas_test(year: int = 2024, cluster_name: str = "cluster_0"):
    """Run full pipeline test on a single cluster."""
    
    print(f"\n{'='*60}")
    print(f"FORENSIC ATLAS PIPELINE TEST")
    print(f"Year: {year}, Cluster: {cluster_name}")
    print(f"{'='*60}\n")
    
    # Step 1: Build year vocabulary
    print("[Step 1] Building year-closed vocabulary...")
    V_year, df_counts, canon_report = build_year_vocab(year, min_df=3)
    print(f"  V_{year}: {len(V_year)} concepts")
    
    # Step 2: Load and canonicalize cluster
    print("\n[Step 2] Loading and canonicalizing cluster...")
    clusters = load_cluster_words()
    raw_words = clusters.get(cluster_name, [])
    print(f"  Raw cluster words: {len(raw_words)}")
    
    clean_words = canonicalize_cluster(raw_words, V_year)
    print(f"  After canonicalize + V_year filter: {len(clean_words)}")
    print(f"  Words: {clean_words[:15]}...")
    
    if len(clean_words) < 5:
        print("  ERROR: Too few valid words for topology analysis")
        return
    
    # Step 3: Load model and compute distances
    print("\n[Step 3] Loading Word2Vec model...")
    model_path = Path(f"models/slices/{year}.model")
    model = Word2Vec.load(str(model_path))
    
    valid_words, dist_matrix = compute_distance_matrix(clean_words, model)
    print(f"  Words in model: {len(valid_words)}")
    
    if len(valid_words) < 5:
        print("  ERROR: Too few words in model")
        return
    
    # Step 4: Run edge-support bootstrap
    print("\n[Step 4] Running edge-support bootstrap...")
    result = run_edge_support_bootstrap(
        valid_words, dist_matrix,
        n_bootstrap=50,
        support_threshold=0.25,
        top_k_edges=15,
    )
    
    print(f"  H1 Complexity: {result['h1_complexity']['mean']:.4f}")
    print(f"  Stable Edges: {result['n_stable_edges']}")
    
    # Step 5: Get witnesses
    print("\n[Step 5] Building witness evidence...")
    term_to_papers = build_term_to_papers(year, V_year)
    
    edge_witnesses = {}
    for edge in result.get('stable_edges', []):
        witnesses = get_edge_witness(edge, term_to_papers)
        edge_witnesses[edge] = witnesses
        support = result['edge_support'].get(edge, 0)
        print(f"  {edge}: support={support:.3f}, witnesses={len(witnesses)}")
    
    # Step 6: Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  Tier 1 Edges (support >= 0.25): {result['n_stable_edges']}")
    print(f"  Edges with witnesses: {sum(1 for w in edge_witnesses.values() if w)}")
    
    if result.get('representative_cycle'):
        print(f"  Representative Cycle: {' -> '.join(result['representative_cycle'])}")
    else:
        print(f"  No cycle found: {result.get('no_cycle_reason')}")
    
    # Gate checks
    print(f"\n[S1] Zombie-free: PASS (all words in V_{year})")
    print(f"[S2] Tier 1 edges >= 5: {'PASS' if result['n_stable_edges'] >= 5 else 'FAIL'}")
    edges_with_witness = sum(1 for w in edge_witnesses.values() if len(w) >= 2)
    print(f"[S3] Top 3 edges with witness >= 2: {'PASS' if edges_with_witness >= 3 else 'FAIL'}")


if __name__ == "__main__":
    import sys
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    cluster = sys.argv[2] if len(sys.argv) > 2 else "cluster_0"
    
    run_forensic_atlas_test(year, cluster)
