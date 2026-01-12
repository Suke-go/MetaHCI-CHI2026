"""
Rolling Backtest Verification for CHI Extended Abstract
=======================================================
Addresses Reviewer Concern: "Early detection validation 2018-2024 is weak/p-hacking."

This script performs a rolling backtest over multiple time windows:
1. 2012 -> 2018
2. 2014 -> 2020
3. 2016 -> 2022
4. 2018 -> 2024

For each window, it:
- Extract H1 boundary edges (Topological Bridges)
- Compute baselines (Louvain Cross-Edges, Edge Betweenness)
- Evaluate "Growing Pairs" and "Emerging Topics" metrics

Finally, it aggregates the results to report mean performance and standard deviation.
"""

import json
import numpy as np
import networkx as nx
from pathlib import Path
from collections import defaultdict
from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform
import argparse

# Reuse logic from tda_baseline_comparison
try:
    import gudhi
    HAS_GUDHI = True
except ImportError:
    HAS_GUDHI = False
    print("Warning: gudhi not available")

try:
    import community as community_louvain
    HAS_LOUVAIN = True
except ImportError:
    HAS_LOUVAIN = False
    print("Warning: python-louvain not available, will use networkx")

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "slices"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
OUTPUT_DIR = PROJECT_ROOT / "results"

def load_word2vec_model(year: int) -> Word2Vec:
    model_path = MODELS_DIR / f"{year}.model"
    if not model_path.exists():
        # Fallback to nearest available model or error
        raise FileNotFoundError(f"Model not found: {model_path}")
    return Word2Vec.load(str(model_path))

def get_vocabulary(model: Word2Vec, min_count: int = 5) -> list:
    words = []
    for word in model.wv.key_to_index:
        if model.wv.get_vecattr(word, "count") >= min_count:
            words.append(word)
    return words

def compute_distance_matrix(words: list, model: Word2Vec) -> np.ndarray:
    vectors = np.array([model.wv[w] for w in words])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = vectors / norms
    dists = pdist(normalized, metric='cosine')
    return squareform(dists)

def build_knn_graph(dist_matrix: np.ndarray, words: list, k: int = 15) -> nx.Graph:
    """Build k-NN graph for fair baseline comparison."""
    G = nx.Graph()
    G.add_nodes_from(range(len(words)))
    
    n = len(words)
    for i in range(n):
        # Get k nearest neighbors
        dists = dist_matrix[i]
        # argsort gives small adjustment for stability, generally 1st is self (dist 0)
        nearest_indices = np.argsort(dists)[1:k+1]
        
        for j in nearest_indices:
            # Use similarity as weight (1 - distance)
            weight = 1.0 - dist_matrix[i, j]
            G.add_edge(i, j, weight=weight)
            
    # Add node labels
    for i, word in enumerate(words):
        G.nodes[i]['word'] = word
        
    return G

def get_louvain_cross_edges(G: nx.Graph, words: list) -> list:
    if HAS_LOUVAIN:
        partition = community_louvain.best_partition(G, weight='weight')
    else:
        communities = nx.community.greedy_modularity_communities(G, weight='weight')
        partition = {}
        for i, comm in enumerate(communities):
            for node in comm:
                partition[node] = i
    
    cross_edges = []
    for u, v in G.edges():
        if partition.get(u, -1) != partition.get(v, -2):
            cross_edges.append((words[u], words[v]))
    
    return cross_edges

def get_betweenness_bridges(G: nx.Graph, words: list, top_n: int = 50) -> list:
    if G.number_of_edges() == 0:
        return []
    
    # Approx betweenness for speed if graph is large, else exact
    if G.number_of_nodes() > 500:
        edge_betweenness = nx.edge_betweenness_centrality(G, k=100, weight='weight')
    else:
        edge_betweenness = nx.edge_betweenness_centrality(G, weight='weight')
    
    sorted_edges = sorted(edge_betweenness.items(), key=lambda x: -x[1])
    
    top_edges = []
    for (u, v), score in sorted_edges[:top_n]:
        top_edges.append((words[u], words[v]))
    
    return top_edges

def get_h1_boundary_edges(dist_matrix: np.ndarray, words: list, min_persistence: float = 0.05) -> list:
    if not HAS_GUDHI:
        return []
    
    # Use AlphaComplex or RipsComplex
    # Rips is standard
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    
    pairs = st.persistence_pairs()
    
    boundary_edges = []
    for birth_simplex, death_simplex in pairs:
        if len(birth_simplex) == 2:
            birth_time = st.filtration(birth_simplex)
            if len(death_simplex) == 0:
                death_time = 1.0
            else:
                death_time = st.filtration(death_simplex)
            
            persistence = death_time - birth_time
            if persistence >= min_persistence:
                u_idx, v_idx = birth_simplex
                boundary_edges.append({
                    'edge': (words[u_idx], words[v_idx]),
                    'persistence': persistence
                })
    
    boundary_edges.sort(key=lambda x: -x['persistence'])
    return boundary_edges

def load_future_frequency(year: int) -> dict:
    word_freq = defaultdict(int)
    total_papers = 0
    
    corpus_path = CORPUS_DIR / f"{year}.txt"
    if corpus_path.exists():
        with open(corpus_path, 'r', encoding='utf-8') as f:
            for line in f:
                text = line.strip().lower()
                if not text: continue
                total_papers += 1
                words_in_paper = set(w.strip('.,;:()') for w in text.split() if len(w.strip('.,;:()')) > 2)
                for w in words_in_paper:
                    word_freq[w] += 1
                    
    if total_papers > 0:
        return {w: (count / total_papers * 100) for w, count in word_freq.items()}
    return {}

def evaluate_metrics(edges: list, freq_base: dict, freq_future: dict) -> dict:
    total = 0
    growing = 0
    emerging = 0
    growth_values = []
    
    for item in edges:
        # H1 edges are dicts, baselines are tuples
        if isinstance(item, dict):
            w1, w2 = item['edge']
        else:
            w1, w2 = item
            
        f1_base = freq_base.get(w1, 0)
        f2_base = freq_base.get(w2, 0)
        f1_fut = freq_future.get(w1, 0)
        f2_fut = freq_future.get(w2, 0)
        
        total += 1
        
        # Growth check
        g1 = (f1_fut - f1_base) / f1_base if f1_base > 0 else (f1_fut if f1_fut > 0 else 0)
        g2 = (f2_fut - f2_base) / f2_base if f2_base > 0 else (f2_fut if f2_fut > 0 else 0)
        
        # Metric 1: Growing Pairs (Both grew)
        if (f1_fut > f1_base) and (f2_fut > f2_base):
            growing += 1
            
        # Metric 2: Emerging Topics (At least one grew > 50% or from 0 to >0.5%)
        is_emerging = False
        if (f1_base > 0 and f1_fut / f1_base > 1.5) or (f2_base > 0 and f2_fut / f2_base > 1.5):
            is_emerging = True
        elif (f1_base == 0 and f1_fut > 0.5) or (f2_base == 0 and f2_fut > 0.5):
            is_emerging = True
            
        if is_emerging:
            emerging += 1
            
    return {
        'total': total,
        'growing_rate': growing / total if total > 0 else 0,
        'emerging_rate': emerging / total if total > 0 else 0
    }

def run_rolling_backtest():
    windows = [
        (2012, 2018),
        (2014, 2020),
        (2016, 2022),
        (2018, 2024)
    ]
    
    top_n = 50
    aggregated_results = defaultdict(lambda: {'growing': [], 'emerging': []})
    
    print(f"Starting Rolling Backtest Analysis over {len(windows)} windows...")
    print(f"{'Window':<15} {'Method':<20} {'Growing%':<10} {'Emerging%':<10}")
    print("-" * 60)
    
    results_detail = []

    for base, future in windows:
        print(f"\nProcessing Window: {base} -> {future}")
        
        try:
            model = load_word2vec_model(base)
            words = get_vocabulary(model)
            if len(words) > 500:
                # Limit to top 500 freq
                w_counts = [(w, model.wv.get_vecattr(w, "count")) for w in words]
                w_counts.sort(key=lambda x: -x[1])
                words = [w for w, c in w_counts[:500]]
                
            dist_matrix = compute_distance_matrix(words, model)
            
            # --- BASELINES on k-NN Graph ---
            G_knn = build_knn_graph(dist_matrix, words, k=15)
            
            louvain_cands = get_louvain_cross_edges(G_knn, words)
            between_cands = get_betweenness_bridges(G_knn, words, top_n)
            
            # --- TDA ---
            h1_cands = get_h1_boundary_edges(dist_matrix, words)
            
            # --- EVALUATION ---
            freq_base = load_future_frequency(base)
            freq_future = load_future_frequency(future)
            
            # Sample top N
            methods = {
                'Louvain': louvain_cands[:top_n],
                'Betweenness': between_cands[:top_n],
                'H1 (Ours)': h1_cands[:top_n]
            }
            
            for name, cands in methods.items():
                metrics = evaluate_metrics(cands, freq_base, freq_future)
                
                aggregated_results[name]['growing'].append(metrics['growing_rate'])
                aggregated_results[name]['emerging'].append(metrics['emerging_rate'])
                
                print(f"{base}->{future:<9} {name:<20} {metrics['growing_rate']*100:4.1f}%      {metrics['emerging_rate']*100:4.1f}%")

                results_detail.append({
                    'window': f"{base}-{future}",
                    'method': name,
                    'growing_rate': metrics['growing_rate'],
                    'emerging_rate': metrics['emerging_rate']
                })
                
        except Exception as e:
            print(f"Skipping window {base}-{future} due to error: {e}")
            
    print("\n" + "=" * 60)
    print("AGGREGATED RESULTS (Mean ± Std Dev)")
    print("=" * 60)
    print(f"{'Method':<20} {'Growing Pairs':<20} {'Emerging Topics':<20}")
    print("-" * 60)
    
    latex_rows = []
    
    for name in methods.keys():
        g_mean = np.mean(aggregated_results[name]['growing']) * 100
        g_std = np.std(aggregated_results[name]['growing']) * 100
        e_mean = np.mean(aggregated_results[name]['emerging']) * 100
        e_std = np.std(aggregated_results[name]['emerging']) * 100
        
        print(f"{name:<20} {g_mean:4.1f}% ± {g_std:4.1f}%      {e_mean:4.1f}% ± {e_std:4.1f}%")
        
        # Prepare Latex Row
        # Format: Method & 32.5 \pm 5.1\% & 45.0 \pm 4.2\% \\
        latex_rows.append(f"{name} & {g_mean:.1f} $\\pm$ {g_std:.1f}\\% & {e_mean:.1f} $\\pm$ {e_std:.1f}\\% \\\\")
        
    print("\nLATEX SNIPPET:")
    print("\n".join(latex_rows))

    # Save to file
    with open(OUTPUT_DIR / "rolling_backtest_results.json", "w") as f:
        json.dump(results_detail, f, indent=2)

if __name__ == "__main__":
    run_rolling_backtest()
