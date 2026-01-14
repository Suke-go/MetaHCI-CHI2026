"""
Degree-Preserving Null Model Validation
=======================================
Validates that H1 structure is not an artifact of degree distribution.
Uses a Mutual k-NN Graph + Double-Edge Swap + Flag Complex Filtration.

Methodology:
1. Construct Weighted Mutual k-NN Graph G_obs from embeddings.
2. Compute Observed H1 Total Persistence using Flag Complex filtration.
3. Generate Null Graphs (M=100):
   - Preserves degree sequence (via double_edge_swap).
   - Randomizes weights (global shuffle of observed weights).
4. Compute Null H1 Statistics.
5. Report Empirical P-value.
"""

import numpy as np
import networkx as nx
import gudhi
from pathlib import Path
from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform
import random
import json

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "slices"
OUTPUT_DIR = PROJECT_ROOT / "results"

def load_word2vec_model(year: int) -> Word2Vec:
    model_path = MODELS_DIR / f"{year}.model"
    return Word2Vec.load(str(model_path))

def get_top_n_words(model: Word2Vec, n: int = 200) -> list:
    """Get top N words by frequency count."""
    # Filter for min_count first to ensure valid words
    valid_words = [w for w in model.wv.key_to_index 
                   if model.wv.get_vecattr(w, "count") >= 5]
    
    # Sort by count descending
    w_counts = [(w, model.wv.get_vecattr(w, "count")) for w in valid_words]
    w_counts.sort(key=lambda x: -x[1])
    return [w for w, c in w_counts[:n]]

def compute_mutual_knn_graph(words: list, model: Word2Vec, k: int = 15) -> nx.Graph:
    """Construct Mutual k-NN Graph."""
    # 1. Compute Distance Matrix
    vectors = np.array([model.wv[w] for w in words])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = vectors / norms
    dists = pdist(normalized, metric='cosine')
    dist_matrix = squareform(dists)
    
    n = len(words)
    adj = defaultdict(set)
    
    # 2. Find k-nearest neighbors for each node
    for i in range(n):
        row = dist_matrix[i]
        # argsort gives 0 (self) as first, so take 1 to k+1
        nn_indices = np.argsort(row)[1:k+1]
        for neighbor in nn_indices:
            adj[i].add(neighbor)
            
    # 3. Create Mutual k-NN Graph (Undirected)
    # Edge (u, v) exists iff u in KNN(v) AND v in KNN(u)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    
    for i in range(n):
        for j in list(adj[i]): # Check candidates
            if i in adj[j]:
                if i < j: # Add once
                    w = dist_matrix[i, j]
                    G.add_edge(i, j, weight=w)
    
    return G

from collections import defaultdict

def compute_h1_total_persistence(G: nx.Graph) -> float:
    """Compute H1 Total Persistence using Flag Complex Filtration."""
    st = gudhi.SimplexTree()
    
    # 1. Insert vertices (filtration 0.0)
    for i in G.nodes():
        st.insert([i], filtration=0.0)
        
    # 2. Insert edges (filtration = weight)
    for u, v, data in G.edges(data=True):
        st.insert([u, v], filtration=data['weight'])
        
    # 3. Expansion (Flag Complex) up to dim 2
    # This automatically adds triangles (2-simplices) when all 3 edges are present
    # The filtration of the triangle is the max of its edge filtrations
    st.expansion(2)
    
    # 4. Compute Persistence
    st.compute_persistence()
    pairs = st.persistence_pairs()
    
    total_persistence = 0.0
    for birth_simplex, death_simplex in pairs:
        # H1 features correspond to pairs (edge, triangle) or (edge, inf)
        # birth_simplex dimension is 1 for H1
        if len(birth_simplex) == 2: 
            birth = st.filtration(birth_simplex)
            if len(death_simplex) == 0:
                death = 1.0 # Or max weight? usually 1.0 for cosine dist
            else:
                death = st.filtration(death_simplex)
            
            p = death - birth
            if p >= 0.05: # Threshold
                total_persistence += p
                
    return total_persistence

def run_null_validation(year=2020, n_words=200, n_nulls=100):
    print(f"Running Degree-Preserving Null Validation for Year {year} (N={n_words}, M={n_nulls})")
    
    # 1. Setup
    model = load_word2vec_model(year)
    words = get_top_n_words(model, n=n_words)
    print(f"Loaded {len(words)} words.")
    
    # 2. Observed Graph
    G_obs = compute_mutual_knn_graph(words, model, k=15)
    print(f"Observed Graph: {G_obs.number_of_nodes()} nodes, {G_obs.number_of_edges()} edges")
    
    # 3. Observed Stat
    print("Computing Observed H1...")
    t_obs = compute_h1_total_persistence(G_obs)
    print(f"Observed Total Persistence: {t_obs:.4f}")
    
    # 4. Null Generation
    print("Generating Nulls...")
    null_stats = []
    
    # Extract weights for shuffling
    observed_weights = [d['weight'] for u, v, d in G_obs.edges(data=True)]
    
    for i in range(n_nulls):
        # Degree Preserving Rewiring
        G_null = G_obs.copy()
        
        # Double Edge Swap (approx 10 steps per edge for mixing)
        # nswaps = 10 * n_edges
        try:
            nx.double_edge_swap(G_null, nswap=10*G_obs.number_of_edges(), max_tries=50000)
        except Exception as e:
            print(f"Warning: Swap failed at {i}: {e}")
            
        # Weight Shuffling (Null-B1: Random Permutation)
        random.shuffle(observed_weights)
        for j, (u, v) in enumerate(G_null.edges()):
            G_null[u][v]['weight'] = observed_weights[j]
            
        # Compute Stat
        t_null = compute_h1_total_persistence(G_null)
        null_stats.append(t_null)
        
        if (i+1) % 10 == 0:
            print(f"  Null {i+1}/{n_nulls}: {t_null:.4f}")
            
    # 5. Statistics
    null_mean = np.mean(null_stats)
    null_std = np.std(null_stats)
    
    # Empirical P-values.
    #
    # In this paper's framing we expect the observed graph to have *lower* total persistence
    # than the degree-preserving nulls (nulls produce many spurious long-lived holes).
    # Therefore the primary one-sided p-value is P(null <= obs).
    count_less_equal = sum(1 for x in null_stats if x <= t_obs)
    p_value_lower = (1 + count_less_equal) / (1 + n_nulls)  # P(null <= obs)
    # Also report the opposite tail for completeness.
    count_greater_equal = sum(1 for x in null_stats if x >= t_obs)
    p_value_upper = (1 + count_greater_equal) / (1 + n_nulls)  # P(null >= obs)
    
    print("\n" + "="*50)
    print("RESULTS: Degree-Preserving Null Model")
    print("="*50)
    print(f"Observed Total Persistence: {t_obs:.4f}")
    print(f"Null Mean:                  {null_mean:.4f}")
    print(f"Null Std:                   {null_std:.4f}")
    print(f"Empirical P-value (lower):  {p_value_lower:.4f}   [P(null <= obs)]")
    print(f"Empirical P-value (upper):  {p_value_upper:.4f}   [P(null >= obs)]")
    
    results = {
        'year': year,
        'n_words': n_words,
        'observed_tp': t_obs,
        'null_mean': null_mean,
        'null_std': null_std,
        # Primary (paper): observed is smaller than null
        'p_value_lower': p_value_lower,
        # Secondary (opposite tail)
        'p_value_upper': p_value_upper,
        'null_values': null_stats
    }
    
    out_path = OUTPUT_DIR / "degree_preserving_null_results.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
        
if __name__ == "__main__":
    run_null_validation()
