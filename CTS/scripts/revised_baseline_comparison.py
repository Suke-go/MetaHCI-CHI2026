"""
Revised Baseline Comparison with Strong Baselines
==================================================
Addresses Reviewer Concerns A1-A5:
- A1: Add 3 strong baselines (Semantic×Under-cooccurrence, Triangle deficit, Link prediction)
- A2: Fix community definition (Louvain only)
- A3: Data-driven epsilon_sep selection
- A4: Non-parametric statistics with CI
- A5: Two-stage integration definition (Raw + IDF-filtered)

This script performs a comprehensive comparison across multiple time windows.
"""

import json
import numpy as np
import networkx as nx
from pathlib import Path
from collections import defaultdict
from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform
from scipy import stats
from itertools import combinations
import argparse
from typing import Dict, List, Tuple, Optional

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
OUTPUT_DIR = PROJECT_ROOT / "results" / "revised_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# DATA LOADING
# ============================================================================

def load_word2vec_model(year: int) -> Word2Vec:
    """Load Word2Vec model for a given year."""
    model_path = MODELS_DIR / f"{year}.model"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return Word2Vec.load(str(model_path))


def get_vocabulary(model: Word2Vec, min_count: int = 5) -> List[str]:
    """Get vocabulary from model, filtered by count."""
    words = []
    for word in model.wv.key_to_index:
        if model.wv.get_vecattr(word, "count") >= min_count:
            words.append(word)
    return words


def compute_distance_matrix(words: List[str], model: Word2Vec) -> np.ndarray:
    """Compute cosine distance matrix for words."""
    vectors = np.array([model.wv[w] for w in words])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = vectors / norms
    dists = pdist(normalized, metric='cosine')
    return squareform(dists)


def compute_similarity_matrix(dist_matrix: np.ndarray) -> np.ndarray:
    """Convert distance matrix to similarity matrix (1 - distance)."""
    return 1.0 - dist_matrix


def load_cooccurrence_data(year: int, words: List[str]) -> Dict[Tuple[str, str], int]:
    """Load co-occurrence counts for word pairs in given year."""
    word_set = set(words)
    cooc_counts = defaultdict(int)
    total_papers = 0
    
    corpus_path = CORPUS_DIR / f"{year}.txt"
    if not corpus_path.exists():
        return cooc_counts, 0
    
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            text = line.strip().lower()
            if not text:
                continue
            total_papers += 1
            paper_words = set(w.strip('.,;:()') for w in text.split() 
                            if w.strip('.,;:()') in word_set)
            
            # Count pairs
            sorted_words = sorted(list(paper_words))
            for i in range(len(sorted_words)):
                for j in range(i + 1, len(sorted_words)):
                    w1, w2 = sorted_words[i], sorted_words[j]
                    if w1 < w2:
                        cooc_counts[(w1, w2)] += 1
                    else:
                        cooc_counts[(w2, w1)] += 1
    
    return dict(cooc_counts), total_papers


def compute_idf_scores(year: int, words: List[str]) -> Dict[str, float]:
    """Compute IDF scores for words (used to filter common words)."""
    word_set = set(words)
    doc_freq = defaultdict(int)
    total_docs = 0
    
    corpus_path = CORPUS_DIR / f"{year}.txt"
    if not corpus_path.exists():
        return {w: 0.0 for w in words}
    
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            text = line.strip().lower()
            if not text:
                continue
            total_docs += 1
            paper_words = set(w.strip('.,;:()') for w in text.split() 
                            if w.strip('.,;:()') in word_set)
            for w in paper_words:
                doc_freq[w] += 1
    
    idf_scores = {}
    for w in words:
        df = doc_freq.get(w, 0)
        if df > 0:
            idf_scores[w] = np.log(total_docs / df)
        else:
            idf_scores[w] = np.log(total_docs + 1)
    
    return idf_scores


# ============================================================================
# GRAPH CONSTRUCTION & DATA-DRIVEN EPSILON_SEP (A3)
# ============================================================================

def find_data_driven_epsilon_sep(dist_matrix: np.ndarray, 
                                  max_comp_threshold: float = 0.30) -> float:
    """
    Data-driven epsilon_sep selection (A3).
    
    Finds epsilon where largest component reaches max_comp_threshold of nodes.
    Returns epsilon just before that point.
    """
    n = len(dist_matrix)
    epsilons = np.linspace(0.0, 0.5, 100)
    max_component_sizes = []
    
    for eps in epsilons:
        # Build graph at this epsilon
        G = nx.Graph()
        G.add_nodes_from(range(n))
        
        for i in range(n):
            for j in range(i + 1, n):
                if dist_matrix[i, j] <= eps:
                    G.add_edge(i, j)
        
        # Find largest component
        if G.number_of_edges() > 0:
            components = list(nx.connected_components(G))
            if components:
                max_size = max(len(c) for c in components) / n
            else:
                max_size = 0.0
        else:
            max_size = 0.0
        
        max_component_sizes.append(max_size)
    
    # Find epsilon just before threshold is reached
    for i, (eps, size) in enumerate(zip(epsilons, max_component_sizes)):
        if size >= max_comp_threshold:
            if i > 0:
                return epsilons[i - 1]  # Return previous epsilon
            else:
                return eps
    
    # If threshold never reached, return median
    return np.median(epsilons)


def build_knn_graph(dist_matrix: np.ndarray, words: List[str], 
                    k: int = 15) -> nx.Graph:
    """Build k-NN graph."""
    G = nx.Graph()
    G.add_nodes_from(range(len(words)))
    
    n = len(words)
    sim_matrix = compute_similarity_matrix(dist_matrix)
    
    for i in range(n):
        # Get k nearest neighbors (by similarity, so largest values)
        similarities = sim_matrix[i]
        nearest_indices = np.argsort(similarities)[::-1][1:k+1]
        
        for j in nearest_indices:
            weight = sim_matrix[i, j]
            G.add_edge(i, j, weight=weight)
    
    # Add node labels
    for i, word in enumerate(words):
        G.nodes[i]['word'] = word
    
    return G


def build_epsilon_graph(dist_matrix: np.ndarray, words: List[str], 
                       epsilon: float) -> nx.Graph:
    """Build graph at specific epsilon threshold."""
    G = nx.Graph()
    G.add_nodes_from(range(len(words)))
    
    n = len(words)
    sim_matrix = compute_similarity_matrix(dist_matrix)
    
    for i in range(n):
        for j in range(i + 1, n):
            if dist_matrix[i, j] <= epsilon:
                weight = sim_matrix[i, j]
                G.add_edge(i, j, weight=weight)
    
    # Add node labels
    for i, word in enumerate(words):
        G.nodes[i]['word'] = word
    
    return G


def get_louvain_communities(G: nx.Graph) -> Dict[int, int]:
    """Get Louvain community assignments (A2: Fixed to Louvain only)."""
    if HAS_LOUVAIN:
        partition = community_louvain.best_partition(G, weight='weight')
    else:
        # Fallback: use networkx greedy modularity
        communities = nx.community.greedy_modularity_communities(G, weight='weight')
        partition = {}
        for i, comm in enumerate(communities):
            for node in comm:
                partition[node] = i
    
    return partition


# ============================================================================
# BASELINE METHODS (A1)
# ============================================================================

def baseline_semantic_under_cooccurrence(
    dist_matrix: np.ndarray,
    words: List[str],
    cooc_counts: Dict[Tuple[str, str], int],
    top_n: int = 50
) -> List[Tuple[str, str, float]]:
    """
    Baseline 1: Semantic Similarity × Under-cooccurrence (A1).
    
    Score = cos(i,j) * (1 / (1 + coocCount_t(i,j)))
    "Similar but not co-occurring"
    """
    n = len(words)
    sim_matrix = compute_similarity_matrix(dist_matrix)
    scores = []
    
    for i in range(n):
        for j in range(i + 1, n):
            w1, w2 = words[i], words[j]
            
            # Get co-occurrence (order-independent)
            pair = (min(w1, w2), max(w1, w2))
            cooc = cooc_counts.get(pair, 0)
            
            # Similarity
            sim = sim_matrix[i, j]
            
            # Score: high similarity, low co-occurrence
            score = sim * (1.0 / (1.0 + cooc))
            
            scores.append((w1, w2, score))
    
    # Sort by score and return top N
    scores.sort(key=lambda x: -x[2])
    return scores[:top_n]


def baseline_triangle_deficit(
    G: nx.Graph,
    words: List[str],
    top_n: int = 50
) -> List[Tuple[str, str, float]]:
    """
    Baseline 2: Triangle Deficit / Edge Embeddedness (A1).
    
    Measures how "bridge-like" an edge is by:
    - Common neighbors (CN)
    - Jaccard coefficient
    - Edge clustering coefficient (triangles / possible triangles)
    
    Bridge edges have low embeddedness (few triangles).
    """
    if G.number_of_edges() == 0:
        return []
    
    scores = []
    
    for u, v in G.edges():
        # Get neighborhoods
        neighbors_u = set(G.neighbors(u))
        neighbors_v = set(G.neighbors(v))
        
        # Common neighbors
        common_neighbors = neighbors_u & neighbors_v
        cn = len(common_neighbors)
        
        # Jaccard coefficient
        union = neighbors_u | neighbors_v
        jaccard = cn / len(union) if len(union) > 0 else 0.0
        
        # Edge clustering coefficient
        # Count triangles (u-v-w where w is common neighbor)
        triangles = 0
        for w in common_neighbors:
            if G.has_edge(u, w) and G.has_edge(v, w):
                triangles += 1
        
        # Possible triangles: min(deg(u)-1, deg(v)-1)
        max_triangles = min(G.degree(u) - 1, G.degree(v) - 1)
        edge_clustering = triangles / max_triangles if max_triangles > 0 else 0.0
        
        # Score: low embeddedness = high bridge potential
        # Use negative of these metrics (lower = better bridge)
        score = 1.0 / (1.0 + cn + jaccard * 10 + edge_clustering * 10)
        
        w1, w2 = words[u], words[v]
        scores.append((w1, w2, score))
    
    # Sort by score (descending) and return top N
    scores.sort(key=lambda x: -x[2])
    return scores[:top_n]


def baseline_link_prediction(
    G: nx.Graph,
    words: List[str],
    top_n: int = 50
) -> List[Tuple[str, str, float]]:
    """
    Baseline 3: Link Prediction Methods (A1).
    
    Uses Adamic-Adar (AA) and Resource Allocation (RA) scores.
    These predict which missing links are likely to form.
    """
    if G.number_of_edges() == 0:
        return []
    
    # Compute scores for all non-edges (missing links)
    non_edges = list(nx.non_edges(G))
    scores = []
    
    for u, v in non_edges:
        # Get common neighbors
        neighbors_u = set(G.neighbors(u))
        neighbors_v = set(G.neighbors(v))
        common_neighbors = neighbors_u & neighbors_v
        
        # Adamic-Adar score
        aa_score = sum(1.0 / np.log(G.degree(z)) 
                      for z in common_neighbors if G.degree(z) > 1)
        
        # Resource Allocation score
        ra_score = sum(1.0 / G.degree(z) 
                      for z in common_neighbors if G.degree(z) > 0)
        
        # Combined score (average)
        combined_score = (aa_score + ra_score) / 2.0
        
        w1, w2 = words[u], words[v]
        scores.append((w1, w2, combined_score))
    
    # Sort by score (descending) and return top N
    scores.sort(key=lambda x: -x[2])
    return scores[:top_n]


def baseline_edge_betweenness(
    G: nx.Graph,
    words: List[str],
    top_n: int = 50
) -> List[Tuple[str, str, float]]:
    """Edge betweenness centrality baseline (existing)."""
    if G.number_of_edges() == 0:
        return []
    
    # Approximate betweenness for large graphs
    if G.number_of_nodes() > 500:
        edge_betweenness = nx.edge_betweenness_centrality(G, k=100, weight='weight')
    else:
        edge_betweenness = nx.edge_betweenness_centrality(G, weight='weight')
    
    scores = []
    for (u, v), score in edge_betweenness.items():
        w1, w2 = words[u], words[v]
        scores.append((w1, w2, score))
    
    scores.sort(key=lambda x: -x[2])
    return scores[:top_n]


def baseline_louvain_cross_edges(
    G: nx.Graph,
    words: List[str],
    epsilon_sep: float,
    dist_matrix: np.ndarray,
    top_n: int = 50
) -> List[Tuple[str, str, float]]:
    """
    Louvain cross-community edges baseline (A2: Fixed to Louvain).
    
    Builds graph at epsilon_sep, finds communities, returns cross-community edges.
    """
    # Build graph at separation scale
    G_sep = build_epsilon_graph(dist_matrix, words, epsilon_sep)
    
    # Get communities
    partition = get_louvain_communities(G_sep)
    
    # Find cross-community edges in k-NN graph
    cross_edges = []
    sim_matrix = compute_similarity_matrix(dist_matrix)
    
    for u in range(len(words)):
        for v in range(u + 1, len(words)):
            if partition.get(u, -1) != partition.get(v, -2):
                # Cross-community edge
                sim = sim_matrix[u, v]
                w1, w2 = words[u], words[v]
                cross_edges.append((w1, w2, sim))
    
    # Sort by similarity and return top N
    cross_edges.sort(key=lambda x: -x[2])
    return cross_edges[:top_n]


# ============================================================================
# H1 BRIDGE DETECTION
# ============================================================================

def get_h1_bridge_edges(
    dist_matrix: np.ndarray,
    words: List[str],
    epsilon_sep: float,
    min_persistence: float = 0.05,
    top_n: int = 50
) -> List[Tuple[str, str, float]]:
    """
    H1 boundary edges with community filtering (A2: Louvain fixed).
    
    Returns edges that:
    1. Are cycle boundary edges of persistent H1 cycles
    2. Span different communities at epsilon_sep
    
    Changed from birth edge to cycle boundary edges (all edges in the representative cycle).
    """
    if not HAS_GUDHI:
        return []
    
    # Build graph at separation scale for community detection
    G_sep = build_epsilon_graph(dist_matrix, words, epsilon_sep)
    partition = get_louvain_communities(G_sep)
    
    # Compute persistent homology
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    
    pairs = st.persistence_pairs()
    
    # Track edges by persistence (to avoid duplicates when multiple cycles share edges)
    edge_to_persistence = {}
    
    for birth_simplex, death_simplex in pairs:
        if len(birth_simplex) == 2:  # Edge birth -> H1 generator
            u_idx, v_idx = birth_simplex[0], birth_simplex[1]
            
            birth_time = st.filtration(birth_simplex)
            if len(death_simplex) == 0:
                death_time = 1.0
            else:
                death_time = st.filtration(death_simplex)
            
            persistence = death_time - birth_time
            if persistence >= min_persistence:
                # Reconstruct representative cycle: birth edge + shortest path
                # Build sublevel set graph (edges with distance < birth_time)
                G_sub = nx.Graph()
                G_sub.add_nodes_from(range(len(words)))
                
                # Add edges with distance < birth_time
                rows, cols = np.where(dist_matrix < birth_time - 1e-6)
                for r, c in zip(rows, cols):
                    if r < c:  # Upper triangle
                        G_sub.add_edge(r, c, weight=dist_matrix[r, c])
                
                # Find shortest path between u and v
                try:
                    path_indices = nx.shortest_path(G_sub, source=u_idx, target=v_idx, weight='weight')
                    
                    # Get all edges in the cycle: path edges + birth edge
                    cycle_edges = []
                    
                    # Path edges (consecutive pairs in path)
                    for i in range(len(path_indices) - 1):
                        p1, p2 = path_indices[i], path_indices[i + 1]
                        if p1 > p2:
                            p1, p2 = p2, p1
                        cycle_edges.append((p1, p2))
                    
                    # Birth edge
                    if u_idx > v_idx:
                        u_idx, v_idx = v_idx, u_idx
                    cycle_edges.append((u_idx, v_idx))
                    
                    # Add cycle edges that span different communities
                    for p1, p2 in cycle_edges:
                        if partition.get(p1, -1) != partition.get(p2, -2):
                            # Edge spans different communities
                            edge_key = (min(words[p1], words[p2]), max(words[p1], words[p2]))
                            # Keep maximum persistence if edge appears in multiple cycles
                            if edge_key not in edge_to_persistence or persistence > edge_to_persistence[edge_key][1]:
                                edge_to_persistence[edge_key] = (edge_key, persistence)
                                
                except nx.NetworkXNoPath:
                    # No path found - birth edge connects two components (should be H0, but appears as H1 due to numerical precision)
                    # In this case, use only the birth edge
                    if partition.get(u_idx, -1) != partition.get(v_idx, -2):
                        edge_key = (min(words[u_idx], words[v_idx]), max(words[u_idx], words[v_idx]))
                        if edge_key not in edge_to_persistence or persistence > edge_to_persistence[edge_key][1]:
                            edge_to_persistence[edge_key] = (edge_key, persistence)
    
    # Convert to list and sort by persistence
    bridge_edges = [(w1, w2, pers) for (w1, w2), (_, pers) in edge_to_persistence.items()]
    bridge_edges.sort(key=lambda x: -x[2])
    return bridge_edges[:top_n]


# ============================================================================
# EVALUATION METRICS (A5: Two-stage integration)
# ============================================================================

def evaluate_integration(
    edges: List[Tuple[str, str, float]],
    base_year: int,
    future_year: int,
    words: List[str],
    idf_scores: Optional[Dict[str, float]] = None,
    idf_threshold_percentile: float = 1.0,  # Filter top 1% most common words
    integration_threshold: int = 5
) -> Dict[str, float]:
    """
    Evaluate integration (A5: Two-stage - Raw and IDF-filtered).
    
    Args:
        idf_threshold_percentile: Percentile threshold for filtering common words.
                                  Words with IDF below this percentile are considered "too common".
    
    Returns:
        - integrated_raw: % of edges reaching threshold in raw counts
        - integrated_idf: % of edges reaching threshold (IDF-filtered, excludes common word pairs)
    """
    # Load future co-occurrence data
    cooc_future, total_papers_future = load_cooccurrence_data(future_year, words)
    
    integrated_raw = 0
    integrated_idf = 0
    total = len(edges)
    
    if total == 0:
        return {
            'integrated_raw_pct': 0.0,
            'integrated_idf_pct': 0.0,
            'total': 0
        }
    
    # Determine IDF threshold for filtering common words
    idf_threshold_value = None
    if idf_scores is not None:
        idf_values = list(idf_scores.values())
        if idf_values:
            # Lower IDF = more common word
            # Filter out top percentile (most common words)
            idf_threshold_value = np.percentile(idf_values, idf_threshold_percentile)
    
    for edge in edges:
        w1, w2 = edge[0], edge[1]
        pair = (min(w1, w2), max(w1, w2))
        cooc_count = cooc_future.get(pair, 0)
        
        # Raw integration: coocCount >= threshold
        if cooc_count >= integration_threshold:
            integrated_raw += 1
            
            # IDF-filtered integration: exclude if BOTH words are too common (low IDF)
            if idf_scores is not None and idf_threshold_value is not None:
                idf1 = idf_scores.get(w1, float('inf'))
                idf2 = idf_scores.get(w2, float('inf'))
                
                # Count only if NOT both words are common (not both have low IDF)
                # Low IDF = common word, so we exclude pairs where both words have low IDF
                if not (idf1 <= idf_threshold_value and idf2 <= idf_threshold_value):
                    integrated_idf += 1
            else:
                # If no IDF scores, use raw count
                integrated_idf = integrated_raw
    
    return {
        'integrated_raw_pct': (integrated_raw / total * 100) if total > 0 else 0.0,
        'integrated_idf_pct': (integrated_idf / total * 100) if total > 0 else 0.0,
        'total': total,
        'integrated_raw_count': integrated_raw,
        'integrated_idf_count': integrated_idf
    }


def compute_overlap(
    edges1: List[Tuple[str, str, float]],
    edges2: List[Tuple[str, str, float]]
) -> float:
    """Compute overlap percentage between two edge lists."""
    set1 = {(min(e[0], e[1]), max(e[0], e[1])) for e in edges1}
    set2 = {(min(e[0], e[1]), max(e[0], e[1])) for e in edges2}
    
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    
    if union == 0:
        return 0.0
    
    return (intersection / union) * 100.0


# ============================================================================
# MAIN EVALUATION FUNCTION
# ============================================================================

def run_evaluation(
    base_year: int,
    future_year: int,
    k: int = 15,
    top_n: int = 50,
    min_persistence: float = 0.05,
    max_comp_threshold: float = 0.30
) -> Dict:
    """Run full evaluation for a single time window."""
    print(f"\n{'='*70}")
    print(f"Evaluation: {base_year} -> {future_year}")
    print(f"{'='*70}")
    
    # Load model and vocabulary
    print(f"\n1. Loading Word2Vec model for {base_year}...")
    model = load_word2vec_model(base_year)
    words = get_vocabulary(model, min_count=5)
    
    # Record actual vocabulary size before limiting
    actual_vocab_size = len(words)
    
    # Limit vocabulary for efficiency
    if len(words) > 500:
        word_counts = [(w, model.wv.get_vecattr(w, "count")) for w in words]
        word_counts.sort(key=lambda x: -x[1])
        words = [w for w, c in word_counts[:500]]
        print(f"   Limited to top 500 words for efficiency (actual vocab size: {actual_vocab_size})")
    
    print(f"   Vocabulary size (used): {len(words)}")
    
    # Compute distance matrix
    print("\n2. Computing distance matrix...")
    dist_matrix = compute_distance_matrix(words, model)
    
    # Data-driven epsilon_sep (A3)
    print("\n3. Computing data-driven epsilon_sep...")
    epsilon_sep = find_data_driven_epsilon_sep(dist_matrix, max_comp_threshold)
    print(f"   epsilon_sep = {epsilon_sep:.4f}")
    
    # Build k-NN graph
    print("\n4. Building k-NN graph...")
    G = build_knn_graph(dist_matrix, words, k=k)
    print(f"   Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    
    # Load co-occurrence data
    print("\n5. Loading co-occurrence data...")
    cooc_base, total_papers_base = load_cooccurrence_data(base_year, words)
    cooc_future, total_papers_future = load_cooccurrence_data(future_year, words)
    
    # Compute IDF scores
    print("\n6. Computing IDF scores...")
    idf_scores = compute_idf_scores(base_year, words)
    
    results = {
        'base_year': base_year,
        'future_year': future_year,
        'epsilon_sep': float(epsilon_sep),
        'vocab_size': len(words),  # Used vocabulary size (after limiting to 500)
        'vocab_size_actual': actual_vocab_size,  # Actual vocabulary size before limiting
        'methods': {}
    }
    
    # Run all methods
    methods = {}
    
    # Method 1: Semantic × Under-cooccurrence
    print("\n7. Baseline 1: Semantic × Under-cooccurrence...")
    edges_sem = baseline_semantic_under_cooccurrence(dist_matrix, words, cooc_base, top_n)
    methods['semantic_under_cooc'] = edges_sem
    print(f"   Found {len(edges_sem)} edges")
    
    # Method 2: Triangle Deficit
    print("\n8. Baseline 2: Triangle Deficit...")
    edges_tri = baseline_triangle_deficit(G, words, top_n)
    methods['triangle_deficit'] = edges_tri
    print(f"   Found {len(edges_tri)} edges")
    
    # Method 3: Link Prediction
    print("\n9. Baseline 3: Link Prediction (AA+RA)...")
    edges_link = baseline_link_prediction(G, words, top_n)
    methods['link_prediction'] = edges_link
    print(f"   Found {len(edges_link)} edges")
    
    # Method 4: Edge Betweenness (existing)
    print("\n10. Baseline 4: Edge Betweenness...")
    edges_bet = baseline_edge_betweenness(G, words, top_n)
    methods['edge_betweenness'] = edges_bet
    print(f"   Found {len(edges_bet)} edges")
    
    # Method 5: Louvain Cross-Edges (A2: Fixed)
    print("\n11. Baseline 5: Louvain Cross-Edges...")
    edges_louv = baseline_louvain_cross_edges(G, words, epsilon_sep, dist_matrix, top_n)
    methods['louvain_cross'] = edges_louv
    print(f"   Found {len(edges_louv)} edges")
    
    # Method 6: H1 Bridges (Our method)
    print("\n12. Our Method: H1 Bridges...")
    edges_h1 = get_h1_bridge_edges(dist_matrix, words, epsilon_sep, min_persistence, top_n)
    methods['h1_bridges'] = edges_h1
    print(f"   Found {len(edges_h1)} edges")
    
    # Evaluate all methods
    print("\n13. Evaluating integration...")
    for method_name, edges in methods.items():
        eval_result = evaluate_integration(
            edges, base_year, future_year, words, idf_scores
        )
        results['methods'][method_name] = {
            'edges': [(e[0], e[1]) for e in edges],  # Store edge pairs only
            'scores': [e[2] for e in edges],  # Store scores
            'evaluation': eval_result
        }
    
    # Compute overlaps with H1
    print("\n14. Computing overlaps...")
    h1_edges = methods['h1_bridges']
    for method_name, edges in methods.items():
        if method_name != 'h1_bridges':
            overlap = compute_overlap(h1_edges, edges)
            results['methods'][method_name]['overlap_with_h1'] = overlap
    
    return results


# ============================================================================
# MULTI-WINDOW EVALUATION (A4: Non-parametric statistics)
# ============================================================================

def run_multi_window_evaluation(
    start_years: List[int] = [2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019],
    horizon: int = 6,
    top_n: int = 50
) -> Dict:
    """
    Run evaluation across multiple time windows (A4).
    
    Uses non-parametric statistics (bootstrap CI, permutation tests).
    """
    print(f"\n{'='*70}")
    print(f"MULTI-WINDOW EVALUATION")
    print(f"Windows: {start_years}")
    print(f"Horizon: {horizon} years")
    print(f"{'='*70}")
    
    all_results = []
    
    for start_year in start_years:
        end_year = start_year + horizon
        if end_year > 2025:
            print(f"Skipping {start_year} (end year {end_year} > 2025)")
            continue
        
        try:
            result = run_evaluation(start_year, end_year, top_n=top_n)
            all_results.append(result)
        except Exception as e:
            print(f"Error evaluating {start_year} -> {end_year}: {e}")
            continue
    
    # Aggregate results
    aggregated = {}
    method_names = ['semantic_under_cooc', 'triangle_deficit', 'link_prediction',
                   'edge_betweenness', 'louvain_cross', 'h1_bridges']
    
    for method_name in method_names:
        integrated_raw_values = []
        integrated_idf_values = []
        
        for result in all_results:
            if method_name in result['methods']:
                eval_result = result['methods'][method_name]['evaluation']
                integrated_raw_values.append(eval_result['integrated_raw_pct'])
                integrated_idf_values.append(eval_result['integrated_idf_pct'])
        
        if integrated_raw_values:
            # Bootstrap confidence intervals
            n_bootstrap = 1000
            bootstrap_raw = []
            bootstrap_idf = []
            
            for _ in range(n_bootstrap):
                sample = np.random.choice(integrated_raw_values, size=len(integrated_raw_values), 
                                        replace=True)
                bootstrap_raw.append(np.mean(sample))
                sample_idf = np.random.choice(integrated_idf_values, size=len(integrated_idf_values),
                                            replace=True)
                bootstrap_idf.append(np.mean(sample_idf))
            
            ci_lower_raw = np.percentile(bootstrap_raw, 2.5)
            ci_upper_raw = np.percentile(bootstrap_raw, 97.5)
            ci_lower_idf = np.percentile(bootstrap_idf, 2.5)
            ci_upper_idf = np.percentile(bootstrap_idf, 97.5)
            
            aggregated[method_name] = {
                'integrated_raw': {
                    'mean': np.mean(integrated_raw_values),
                    'std': np.std(integrated_raw_values),
                    'ci_lower': float(ci_lower_raw),
                    'ci_upper': float(ci_upper_raw),
                    'values': integrated_raw_values
                },
                'integrated_idf': {
                    'mean': np.mean(integrated_idf_values),
                    'std': np.std(integrated_idf_values),
                    'ci_lower': float(ci_lower_idf),
                    'ci_upper': float(ci_upper_idf),
                    'values': integrated_idf_values
                }
            }
    
    # Permutation test for H1 vs best baseline
    print("\n15. Running permutation tests...")
    if 'h1_bridges' in aggregated and len(aggregated) > 1:
        h1_values = aggregated['h1_bridges']['integrated_raw']['values']
        
        for method_name in method_names:
            if method_name != 'h1_bridges' and method_name in aggregated:
                baseline_values = aggregated[method_name]['integrated_raw']['values']
                
                # Permutation test
                observed_diff = np.mean(h1_values) - np.mean(baseline_values)
                n_perm = 10000
                perm_diffs = []
                
                combined = np.concatenate([h1_values, baseline_values])
                n_h1 = len(h1_values)
                
                for _ in range(n_perm):
                    np.random.shuffle(combined)
                    perm_h1 = combined[:n_h1]
                    perm_baseline = combined[n_h1:]
                    perm_diffs.append(np.mean(perm_h1) - np.mean(perm_baseline))
                
                p_value = np.mean(np.array(perm_diffs) >= observed_diff)
                aggregated[method_name]['permutation_test_vs_h1'] = {
                    'p_value': float(p_value),
                    'observed_diff': float(observed_diff)
                }
    
    return {
        'window_results': all_results,
        'aggregated': aggregated,
        'n_windows': len(all_results)
    }


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Revised Baseline Comparison')
    parser.add_argument('--single', action='store_true', help='Run single window evaluation')
    parser.add_argument('--base-year', type=int, default=2012, help='Base year for single evaluation')
    parser.add_argument('--future-year', type=int, default=2018, help='Future year for single evaluation')
    parser.add_argument('--top-n', type=int, default=50, help='Top N edges to evaluate')
    parser.add_argument('--output', type=str, default=None, help='Output file path')
    
    args = parser.parse_args()
    
    if args.single:
        result = run_evaluation(args.base_year, args.future_year, top_n=args.top_n)
        output_path = args.output or OUTPUT_DIR / f"evaluation_{args.base_year}_{args.future_year}.json"
    else:
        result = run_multi_window_evaluation(top_n=args.top_n)
        output_path = args.output or OUTPUT_DIR / "multi_window_evaluation.json"
    
    # Save results
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    
    print(f"\n{'='*70}")
    print(f"Results saved to: {output_path}")
    print(f"{'='*70}")
    
    # Print summary
    if 'aggregated' in result:
        print("\nAGGREGATED RESULTS (Integrated Raw %):")
        print("-" * 70)
        for method_name, data in result['aggregated'].items():
            raw = data['integrated_raw']
            print(f"{method_name:25s} {raw['mean']:6.2f}% ± {raw['std']:5.2f}% "
                  f"[CI: {raw['ci_lower']:5.2f}%, {raw['ci_upper']:5.2f}%]")


if __name__ == "__main__":
    main()

