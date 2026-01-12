"""Edge-Support Bootstrap for Forensic Atlas.

Key changes from original fast_bootstrap.py:
1. Edge-based stability (not cycle-match)
2. Year-closed vocabulary enforcement
3. kNN graph on boundary vertices for edge extraction
4. Representative cycle selection from stable subgraph
"""

import json
import logging
import numpy as np
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Optional

try:
    import gudhi
except ImportError:
    gudhi = None

try:
    import networkx as nx
except ImportError:
    nx = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# Edge Extraction from Boundary
# ============================================================

def extract_boundary_edges(
    dist_matrix: np.ndarray,
    words: list[str],
    max_edge_length: float = 0.5,
    persistence_threshold: float = 0.02,
    k_neighbors: int = 5,
) -> tuple[float, set[tuple[str, str]], set[str]]:
    """Extract edges from H1 boundary vertices using kNN graph.
    
    Returns:
        (h1_complexity, boundary_edges, boundary_vertices)
    """
    if gudhi is None:
        raise ImportError("gudhi is required")
    
    n = len(words)
    if n < 3:
        return 0.0, set(), set()
    
    # Build Rips complex
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=max_edge_length)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    
    # Collect H1 boundary vertices
    pairs = st.persistence_pairs()
    h1_persistences = []
    boundary_vertex_indices = set()
    
    for birth_simplex, death_simplex in pairs:
        if len(birth_simplex) == 2:  # H1 (edge births)
            if len(death_simplex) == 0:
                persistence = max_edge_length - st.filtration(birth_simplex)
            else:
                persistence = st.filtration(death_simplex) - st.filtration(birth_simplex)
            
            if persistence >= persistence_threshold:
                h1_persistences.append(persistence)
                boundary_vertex_indices.update(birth_simplex)
                if len(death_simplex) == 3:
                    boundary_vertex_indices.update(death_simplex)
    
    h1_complexity = np.sqrt(np.sum(np.array(h1_persistences) ** 2)) if h1_persistences else 0.0
    
    # Map indices to words
    boundary_vertices = {words[i] for i in boundary_vertex_indices if i < n}
    
    if len(boundary_vertices) < 2:
        return h1_complexity, set(), boundary_vertices
    
    # Build kNN graph on boundary vertices
    boundary_indices = sorted([i for i in boundary_vertex_indices if i < n])
    sub_dist = dist_matrix[np.ix_(boundary_indices, boundary_indices)]
    
    edges = set()
    k = min(k_neighbors, len(boundary_indices) - 1)
    
    for i, idx_i in enumerate(boundary_indices):
        # Find k nearest neighbors
        distances = sub_dist[i].copy()
        distances[i] = np.inf  # Exclude self
        nearest = np.argsort(distances)[:k]
        
        for j in nearest:
            idx_j = boundary_indices[j]
            # Create ordered edge tuple
            u, v = words[idx_i], words[idx_j]
            edge = tuple(sorted([u, v]))
            edges.add(edge)
    
    return h1_complexity, edges, boundary_vertices


# ============================================================
# Edge-Support Bootstrap
# ============================================================

def run_edge_support_bootstrap(
    words: list[str],
    dist_matrix: np.ndarray,
    n_bootstrap: int = 30,
    subsample_ratio: float = 0.8,
    seed: int = 42,
    support_threshold: float = 0.25,
    top_k_edges: int = 10,
) -> dict:
    """Run bootstrap with edge-support stability.
    
    Returns:
        {
            "h1_complexity": {...},
            "edge_support": {edge: support, ...},
            "stable_edges": [...],
            "representative_cycle": [...] or None,
            "n_bootstrap": int,
        }
    """
    np.random.seed(seed)
    
    n = len(words)
    if n < 3:
        return {"error": "Too few words", "n_words": n}
    
    # Bootstrap sampling
    edge_counter = Counter()
    h1_values = []
    
    for b in range(n_bootstrap):
        # Subsample
        sample_size = int(n * subsample_ratio)
        indices = np.random.choice(n, size=sample_size, replace=True)
        unique_indices = np.unique(indices)
        
        sample_words = [words[i] for i in unique_indices]
        sample_dist = dist_matrix[np.ix_(unique_indices, unique_indices)]
        
        # Extract edges
        h1, edges, _ = extract_boundary_edges(sample_dist, sample_words)
        h1_values.append(h1)
        
        for edge in edges:
            edge_counter[edge] += 1
    
    # Compute edge support
    edge_support = {
        edge: count / n_bootstrap 
        for edge, count in edge_counter.items()
    }
    
    # Stable edges (absolute + top-K)
    stable_by_threshold = {e for e, s in edge_support.items() if s >= support_threshold}
    top_k = set(sorted(edge_support.keys(), key=lambda e: -edge_support[e])[:top_k_edges])
    stable_edges = stable_by_threshold & top_k if stable_by_threshold else top_k
    
    # Build stable subgraph and find representative cycle
    rep_cycle = None
    no_cycle_reason = None
    
    if nx is not None and len(stable_edges) >= 3:
        G = nx.Graph()
        for u, v in stable_edges:
            G.add_edge(u, v, support=edge_support[(u, v) if (u, v) in edge_support else (v, u)])
        
        # Find cycles of length 4-6
        try:
            cycles = []
            for node in G.nodes():
                for cycle in nx.simple_cycles(G.to_directed()):
                    if 4 <= len(cycle) <= 6:
                        # Score by average support
                        cycle_edges = [(cycle[i], cycle[(i+1) % len(cycle)]) for i in range(len(cycle))]
                        avg_support = np.mean([
                            edge_support.get(tuple(sorted(e)), 0) 
                            for e in cycle_edges
                        ])
                        cycles.append((cycle, avg_support))
            
            if cycles:
                # Select best cycle
                best = max(cycles, key=lambda x: x[1])
                rep_cycle = best[0]
            else:
                no_cycle_reason = "no_cycle_4_6"
        except Exception as e:
            no_cycle_reason = f"cycle_error: {e}"
    else:
        no_cycle_reason = "insufficient_edges" if len(stable_edges) < 3 else "networkx_missing"
    
    # H1 statistics
    h1_array = np.array(h1_values)
    
    return {
        "h1_complexity": {
            "mean": float(np.mean(h1_array)),
            "std": float(np.std(h1_array)),
            "ci_low": float(np.percentile(h1_array, 2.5)),
            "ci_high": float(np.percentile(h1_array, 97.5)),
        },
        "edge_support": {
            f"{e[0]}--{e[1]}": s 
            for e, s in sorted(edge_support.items(), key=lambda x: -x[1])[:50]
        },
        "stable_edges": [f"{e[0]}--{e[1]}" for e in stable_edges],
        "n_stable_edges": len(stable_edges),
        "representative_cycle": rep_cycle,
        "no_cycle_reason": no_cycle_reason,
        "n_bootstrap": n_bootstrap,
        "support_threshold": support_threshold,
    }


# ============================================================
# Testing
# ============================================================

if __name__ == "__main__":
    from gensim.models import Word2Vec
    
    # Load a model and test
    model_path = Path("models/slices/2024.model")
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        exit(1)
    
    model = Word2Vec.load(str(model_path))
    
    # Test with top concepts from vocabulary
    test_words = ["vr", "llm", "accessibility", "privacy", "mental_health", 
                  "ar", "generative_ai", "human_ai_interaction"]
    test_words = [w for w in test_words if w in model.wv]
    
    if len(test_words) < 3:
        print("Not enough words in model")
        exit(1)
    
    print(f"Testing with {len(test_words)} words: {test_words}")
    
    # Compute distance matrix
    vectors = np.array([model.wv[w] for w in test_words])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors_norm = vectors / (norms + 1e-10)
    cos_sim = np.dot(vectors_norm, vectors_norm.T)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    dist_matrix = np.arccos(cos_sim) / np.pi
    
    # Run bootstrap
    result = run_edge_support_bootstrap(
        test_words, dist_matrix,
        n_bootstrap=30,
        support_threshold=0.25,
    )
    
    print("\n=== Edge-Support Bootstrap Results ===")
    print(f"H1 Complexity: {result['h1_complexity']['mean']:.4f}")
    print(f"Stable Edges ({result['n_stable_edges']}):")
    for edge in result['stable_edges'][:10]:
        support = result['edge_support'].get(edge, 0)
        print(f"  {edge}: {support:.3f}")
    
    if result['representative_cycle']:
        print(f"\nRepresentative Cycle: {' -> '.join(result['representative_cycle'])}")
    else:
        print(f"\nNo cycle found: {result['no_cycle_reason']}")
