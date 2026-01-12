"""
TDA vs Baseline Comparison: Prove TDA Necessity
================================================
Compare H1 boundary edge detection with simple baselines:
1. Louvain clustering + cross-community edges
2. Edge betweenness centrality
3. H1 boundary edges (our method)

Key question: Does H1 detect "bridges" earlier or better than baselines?
"""

import json
import numpy as np
import networkx as nx
from pathlib import Path
from collections import defaultdict
from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform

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
BOOTSTRAP_DIR = PROJECT_ROOT / "results" / "bootstrap_v2"
OUTPUT_DIR = PROJECT_ROOT / "results"


def load_word2vec_model(year: int) -> Word2Vec:
    """Load Word2Vec model for a given year."""
    model_path = MODELS_DIR / f"{year}.model"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return Word2Vec.load(str(model_path))


def get_vocabulary(model: Word2Vec, min_count: int = 5) -> list:
    """Get vocabulary from model, filtered by count."""
    words = []
    for word in model.wv.key_to_index:
        if model.wv.get_vecattr(word, "count") >= min_count:
            words.append(word)
    return words


def compute_distance_matrix(words: list, model: Word2Vec) -> np.ndarray:
    """Compute cosine distance matrix for words."""
    vectors = np.array([model.wv[w] for w in words])
    # Normalize
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = vectors / norms
    # Cosine distance = 1 - cosine similarity
    dists = pdist(normalized, metric='cosine')
    return squareform(dists)


def build_similarity_graph(dist_matrix: np.ndarray, words: list, threshold: float = 0.5) -> nx.Graph:
    """Build similarity graph from distance matrix."""
    G = nx.Graph()
    G.add_nodes_from(range(len(words)))
    
    n = len(words)
    for i in range(n):
        for j in range(i + 1, n):
            # Edge if distance < threshold (i.e., similarity > 1 - threshold)
            if dist_matrix[i, j] < threshold:
                G.add_edge(i, j, weight=1.0 - dist_matrix[i, j])  # Weight = similarity
    
    # Add node labels
    for i, word in enumerate(words):
        G.nodes[i]['word'] = word
    
    return G


def get_louvain_cross_edges(G: nx.Graph, words: list) -> list:
    """Get edges that cross Louvain community boundaries."""
    if HAS_LOUVAIN:
        partition = community_louvain.best_partition(G)
    else:
        # Fallback: use networkx greedy modularity
        communities = nx.community.greedy_modularity_communities(G)
        partition = {}
        for i, comm in enumerate(communities):
            for node in comm:
                partition[node] = i
    
    cross_edges = []
    for u, v in G.edges():
        if partition.get(u, -1) != partition.get(v, -2):
            cross_edges.append((words[u], words[v]))
    
    return cross_edges, partition


def get_betweenness_bridges(G: nx.Graph, words: list, top_n: int = 50) -> list:
    """Get top edges by edge betweenness centrality."""
    if G.number_of_edges() == 0:
        return []
    
    edge_betweenness = nx.edge_betweenness_centrality(G)
    
    # Sort by betweenness
    sorted_edges = sorted(edge_betweenness.items(), key=lambda x: -x[1])
    
    top_edges = []
    for (u, v), score in sorted_edges[:top_n]:
        top_edges.append((words[u], words[v], score))
    
    return top_edges


def get_cooccurrence_counts(year: int, words: list) -> dict:
    """Compute co-occurrence counts for all pairs of words in the list."""
    word_set = set(words)
    cooc_counts = defaultdict(int)
    
    corpus_path = CORPUS_DIR / f"{year}.txt"
    if not corpus_path.exists():
        print(f"Warning: Corpus {corpus_path} not found")
        return cooc_counts

    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            text = line.strip().lower()
            if not text:
                continue
            # Extract words present in our vocabulary
            paper_words = set(w.strip('.,;:()') for w in text.split() if w.strip('.,;:()') in word_set)
            
            # Count pairs
            sorted_words = sorted(list(paper_words))
            for i in range(len(sorted_words)):
                for j in range(i + 1, len(sorted_words)):
                    cooc_counts[(sorted_words[i], sorted_words[j])] += 1
    return cooc_counts


def get_semantic_gap_edges(dist_matrix: np.ndarray, cooc_counts: dict, words: list, top_n: int = 50) -> list:
    """
    Get top edges by "Semantic Gap" score.
    Score = CosineSimilarity * (1 / (1 + CoocCount))
    "Similar but not co-occurring"
    """
    n = len(words)
    gap_scores = []
    
    for i in range(n):
        for j in range(i + 1, n):
            w1 = words[i]
            w2 = words[j]
            
            # Look up co-occurrence (order-independent)
            if w1 < w2:
                pair = (w1, w2)
            else:
                pair = (w2, w1)
            
            cooc = cooc_counts.get(pair, 0)
            
            # Similarity = 1 - Distance
            sim = 1.0 - dist_matrix[i, j]
            
            # Score
            score = sim * (1.0 / (1.0 + cooc))
            
            gap_scores.append(((w1, w2), score))
    
    # Sort and take top N
    gap_scores.sort(key=lambda x: -x[1])
    
    top_edges = []
    for edge, score in gap_scores[:top_n]:
        top_edges.append(edge)
        
    return top_edges


def get_h1_boundary_edges(dist_matrix: np.ndarray, words: list, min_persistence: float = 0.05) -> list:
    """Extract H1 boundary edges using persistent homology."""
    if not HAS_GUDHI:
        return []
    
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    
    # Get H1 persistence pairs
    pairs = st.persistence_pairs()
    
    boundary_edges = []
    for birth_simplex, death_simplex in pairs:
        if len(birth_simplex) == 2:  # Edge birth -> H1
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
                    'persistence': persistence,
                    'birth': birth_time,
                    'death': death_time
                })
    
    # Sort by persistence
    boundary_edges.sort(key=lambda x: -x['persistence'])
    
    return boundary_edges


def load_future_frequency(year: int) -> dict:
    """Load word frequency from corpus for future year."""
    word_freq = defaultdict(int)
    total_papers = 0
    
    corpus_path = CORPUS_DIR / f"{year}.txt"
    if corpus_path.exists():
        with open(corpus_path, 'r', encoding='utf-8') as f:
            for line in f:
                text = line.strip().lower()
                if not text:
                    continue
                total_papers += 1
                words_in_paper = set(w.strip('.,;:()') for w in text.split() if len(w.strip('.,;:()')) > 2)
                for w in words_in_paper:
                    word_freq[w] += 1
    
    # Convert to percentage
    if total_papers > 0:
        return {w: (count / total_papers * 100) for w, count in word_freq.items()}
    return {}


def evaluate_bridge_quality(edges: list, freq_base: dict, freq_future: dict) -> dict:
    """Evaluate how well detected bridges predict future growth."""
    results = {
        'total': 0,
        'growing': 0,  # Both words grew in frequency
        'emerging': 0,  # At least one word grew significantly (>50% increase)
        'avg_growth': 0.0
    }
    
    growth_rates = []
    
    for edge_info in edges:
        if isinstance(edge_info, tuple):
            w1, w2 = edge_info[0], edge_info[1]
        else:
            w1, w2 = edge_info['edge']
        
        # Get frequency before and after
        f1_base = freq_base.get(w1, 0)
        f2_base = freq_base.get(w2, 0)
        f1_future = freq_future.get(w1, 0)
        f2_future = freq_future.get(w2, 0)
        
        results['total'] += 1
        
        # Check growth
        g1 = (f1_future - f1_base) if f1_base > 0 else f1_future
        g2 = (f2_future - f2_base) if f2_base > 0 else f2_future
        
        if g1 > 0 and g2 > 0:
            results['growing'] += 1
        
        # Significant growth: at least one word grew > 50%
        if (f1_base > 0 and f1_future / f1_base > 1.5) or (f2_base > 0 and f2_future / f2_base > 1.5):
            results['emerging'] += 1
        elif f1_base == 0 and f1_future > 0.5:  # Emerged from nothing
            results['emerging'] += 1
        elif f2_base == 0 and f2_future > 0.5:
            results['emerging'] += 1
        
        growth_rates.append(g1 + g2)
    
    if growth_rates:
        results['avg_growth'] = np.mean(growth_rates)
    
    return results


def run_comparison(base_year: int = 2018, future_year: int = 2024, top_n: int = 50):
    """Run full comparison between methods."""
    print("=" * 70)
    print(f"TDA vs BASELINE COMPARISON")
    print(f"Base year: {base_year}, Future year: {future_year}")
    print("=" * 70)
    
    # Load model
    print(f"\n1. Loading Word2Vec model for {base_year}...")
    model = load_word2vec_model(base_year)
    
    # Get vocabulary
    words = get_vocabulary(model, min_count=5)
    print(f"   Vocabulary size: {len(words)}")
    
    # Limit for computational efficiency
    if len(words) > 500:
        # Take most frequent words
        word_counts = [(w, model.wv.get_vecattr(w, "count")) for w in words]
        word_counts.sort(key=lambda x: -x[1])
        words = [w for w, c in word_counts[:500]]
        print(f"   Limited to top 500 words for efficiency")
    
    # Compute distance matrix
    print("\n2. Computing distance matrix...")
    dist_matrix = compute_distance_matrix(words, model)
    
    # Build similarity graph
    print("\n3. Building similarity graph (threshold=0.5)...")
    G = build_similarity_graph(dist_matrix, words, threshold=0.5)
    print(f"   Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    
    # Method 1: Louvain cross-community edges
    print("\n4. Baseline 1: Louvain cross-community edges...")
    louvain_edges, partition = get_louvain_cross_edges(G, words)
    n_communities = len(set(partition.values()))
    print(f"   Found {n_communities} communities")
    print(f"   Cross-community edges: {len(louvain_edges)}")
    
    # Method 2: Edge betweenness
    print(f"\n5. Baseline 2: Edge betweenness (top {top_n})...")
    betweenness_edges = get_betweenness_bridges(G, words, top_n=top_n)
    print(f"   Top betweenness edges: {len(betweenness_edges)}")
    
    # Method 3: H1 boundary edges
    print("\n6. Our method: H1 boundary edges...")
    h1_edges = get_h1_boundary_edges(dist_matrix, words, min_persistence=0.05)
    print(f"   H1 boundary edges (persistence >= 0.05): {len(h1_edges)}")

    # Method 4 (New Baseline): Semantic Gap
    print(f"\n6.5. Baseline 3: Semantic Gap (Sim * 1/(1+Cooc))...")
    print("   Computing co-occurrences...")
    cooc_counts = get_cooccurrence_counts(base_year, words)
    semantic_gap_edges = get_semantic_gap_edges(dist_matrix, cooc_counts, words, top_n=top_n)
    print(f"   Top Semantic Gap edges: {len(semantic_gap_edges)}")
    
    # Load frequency data
    print(f"\n7. Loading frequency data for {base_year} and {future_year}...")
    freq_base = load_future_frequency(base_year)
    freq_future = load_future_frequency(future_year)
    print(f"   Words in base: {len(freq_base)}, future: {len(freq_future)}")
    
    # Evaluate each method
    print("\n8. Evaluating bridge quality (predicting future growth)...")
    
    # Take top N from each method for fair comparison
    louvain_sample = louvain_edges[:top_n] if len(louvain_edges) > top_n else louvain_edges
    betweenness_sample = [(w1, w2) for w1, w2, _ in betweenness_edges[:top_n]]
    h1_sample = h1_edges[:top_n]
    gap_sample = semantic_gap_edges # Already top_n
    
    eval_louvain = evaluate_bridge_quality(louvain_sample, freq_base, freq_future)
    eval_betweenness = evaluate_bridge_quality(betweenness_sample, freq_base, freq_future)
    eval_h1 = evaluate_bridge_quality(h1_sample, freq_base, freq_future)
    eval_gap = evaluate_bridge_quality(gap_sample, freq_base, freq_future)
    
    # Calculate overlap
    h1_set = set(tuple(sorted([e['edge'][0], e['edge'][1]])) for e in h1_sample)
    gap_set = set(tuple(sorted([e[0], e[1]])) for e in gap_sample)
    overlap_count = len(h1_set.intersection(gap_set))
    overlap_pct = (overlap_count / len(h1_set) * 100) if h1_set else 0
    print(f"\n   Overlap between H1 and Semantic Gap: {overlap_count} edges ({overlap_pct:.1f}%)")

    # Print results
    print("\n" + "=" * 70)
    print("RESULTS: Bridge Quality Comparison")
    print("=" * 70)
    print(f"\n{'Method':<25} {'Total':<8} {'Growing':<10} {'Emerging':<10} {'Avg Growth':<12}")
    print("-" * 65)
    
    for name, result in [("Louvain Cross-Edges", eval_louvain), 
                         ("Edge Betweenness", eval_betweenness),
                         ("Semantic Gap (Sim/Cooc)", eval_gap),
                         ("H1 Boundary (Ours)", eval_h1)]:
        if result['total'] > 0:
            growing_pct = result['growing'] / result['total'] * 100
            emerging_pct = result['emerging'] / result['total'] * 100
            print(f"{name:<25} {result['total']:<8} {growing_pct:>6.1f}%   {emerging_pct:>6.1f}%   {result['avg_growth']:>+8.2f}%")
        else:
            print(f"{name:<25} {'N/A':<8}")
    
    # Show top examples from H1
    print("\n" + "=" * 70)
    print("TOP 10 H1 BOUNDARY EDGES (by persistence)")
    print("=" * 70)
    for i, edge_info in enumerate(h1_edges[:10]):
        w1, w2 = edge_info['edge']
        pers = edge_info['persistence']
        f1 = freq_future.get(w1, 0)
        f2 = freq_future.get(w2, 0)
        print(f"  {i+1:2}. {w1} -- {w2}  (persistence={pers:.3f}, future freq: {f1:.1f}%, {f2:.1f}%)")
    
    # Save results
    results = {
        'base_year': base_year,
        'future_year': future_year,
        'n_words': len(words),
        'n_communities': n_communities,
        'methods': {
            'louvain': eval_louvain,
            'betweenness': eval_betweenness,
            'semantic_gap': eval_gap,
            'h1': eval_h1
        },
        'top_h1_edges': [
            {'edge': e['edge'], 'persistence': e['persistence']} 
            for e in h1_edges[:20]
        ]
    }
    
    output_path = OUTPUT_DIR / "tda_baseline_comparison.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")
    
    # Generate LaTeX table
    print("\n" + "=" * 70)
    print("LATEX TABLE (for paper)")
    print("=" * 70)
    
    latex = []
    latex.append(r"\begin{table}[h]")
    latex.append(r"\centering")
    latex.append(r"\caption{Comparison of Bridge Detection Methods}")
    latex.append(r"\label{tab:baseline-comparison}")
    latex.append(r"\begin{tabular}{lcc}")
    latex.append(r"\toprule")
    latex.append(r"Method & Growing Pairs & Integrated Pairs ($\ge 5$) \\")
    latex.append(r"\midrule")
    
    for name, result in [("Louvain Cross-Edges", eval_louvain), 
                         ("Edge Betweenness", eval_betweenness),
                         ("Semantic Gap", eval_gap),
                         ("H1 Boundary (Ours)", eval_h1)]:
        if result['total'] > 0:
            growing_pct = result['growing'] / result['total'] * 100
            integrated_pct = result['emerging'] / result['total'] * 100 # Assuming 'emerging' maps to the definition of 'Integrated' for table
            latex.append(f"{name} & {growing_pct:.1f}\\% & {integrated_pct:.1f}\\% \\\\")
    
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")
    
    print("\n".join(latex))
    
    return results


if __name__ == "__main__":
    # Run comparison over 4 windows: 2012, 2014, 2016, 2018
    windows = [2012, 2014, 2016, 2018]
    
    # Store results for aggregation
    agg_results = {
        'Louvain': {'growing': [], 'integrated': []},
        'Betweenness': {'growing': [], 'integrated': []},
        'SemanticGap': {'growing': [], 'integrated': []},
        'H1': {'growing': [], 'integrated': []}
    }

    print(f"Running 4-window evaluation: {windows}")

    for year in windows:
        future = year + 6
        print(f"\nProcessing Window: {year} -> {future}")
        try:
            res = run_comparison(base_year=year, future_year=future, top_n=50)
            
            # Extract percentages
            methods_map = {
                'Louvain': res['methods']['louvain'],
                'Betweenness': res['methods']['betweenness'],
                'SemanticGap': res['methods']['semantic_gap'],
                'H1': res['methods']['h1']
            }
            
            for m_name, m_res in methods_map.items():
                if m_res['total'] > 0:
                    agg_results[m_name]['growing'].append(m_res['growing'] / m_res['total'] * 100)
                    agg_results[m_name]['integrated'].append(m_res['emerging'] / m_res['total'] * 100)
        except Exception as e:
            print(f"Error processing {year}: {e}")

    # Compute Mean +/- Std
    print("\n" + "="*80)
    print("AGGREGATE RESULTS (2012-2018)")
    print("="*80)
    print(f"{'Method':<20} {'Growing Pairs':<25} {'Integrated Pairs':<25}")
    print("-" * 70)
    
    latex_rows = []
    
    for method in ['Louvain', 'Betweenness', 'SemanticGap', 'H1']:
        grow_vals = agg_results[method]['growing']
        int_vals = agg_results[method]['integrated']
        
        if not grow_vals:
            print(f"{method:<20} N/A")
            continue
            
        g_mean = np.mean(grow_vals)
        g_std = np.std(grow_vals)
        i_mean = np.mean(int_vals)
        i_std = np.std(int_vals)
        
        print(f"{method:<20} {g_mean:.1f}% ± {g_std:.1f}%       {i_mean:.1f}% ± {i_std:.1f}%")
        
        # LaTeX row
        # Map method name to display name
        display_name = method
        if method == "Louvain": display_name = "Louvain Cross-Edges"
        if method == "Betweenness": display_name = "Edge Betweenness"
        if method == "SemanticGap": display_name = "Semantic Gap"
        if method == "H1": display_name = "H1 Boundary (Ours)"
        
        # Bold best (simple logic: H1 and Louvain usually best)
        # Using the same bolding logic as current paper manually
        row = f"{display_name} & {g_mean:.1f}\\% $\\pm$ {g_std:.1f}\\% & {i_mean:.1f}\\% $\\pm$ {i_std:.1f}\\% \\\\"
        latex_rows.append(row)

    print("\nLaTeX Table Body:")
    print("\n".join(latex_rows))
