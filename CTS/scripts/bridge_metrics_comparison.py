"""
Bridge Metrics Comparison: TDA vs CN/Jaccard/ECC
================================================
Compares TDA H1 boundary edges against standard "structural hole" / weak tie metrics
on the k-NN similarity graph.

Metrics (Ascending sort = More "Bridge-like"):
1. Common Neighbors (CN): |N(u) ∩ N(v)|
2. Jaccard Coefficient: |N(u) ∩ N(v)| / |N(u) ∪ N(v)|
3. Edge Clustering Coeff (ECC): |N(u) ∩ N(v)| / min(deg(u)-1, deg(v)-1)

Hypothesis: TDA finds "cleaner" bridges than these local metrics.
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

# Copying core setup from tda_baseline_comparison.py for standalone execution
PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "slices"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
OUTPUT_DIR = PROJECT_ROOT / "results"

def load_word2vec_model(year: int) -> Word2Vec:
    model_path = MODELS_DIR / f"{year}.model"
    if not model_path.exists():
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

def build_similarity_graph(dist_matrix: np.ndarray, words: list, threshold: float = 0.5) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(len(words)))
    n = len(words)
    # Using numpy for faster edge addition if possible, but loop is clear
    # Only adding edges where similarity > 1-threshold
    # distance < threshold => similarity > 1-threshold
    # Let's trust the loop for Top-500 logic (fast enough)
    for i in range(n):
        for j in range(i + 1, n):
            if dist_matrix[i, j] < threshold:
                G.add_edge(i, j, weight=1.0 - dist_matrix[i, j])
    
    for i, word in enumerate(words):
        G.nodes[i]['word'] = word
    return G

def get_h1_boundary_edges(dist_matrix: np.ndarray, words: list, min_persistence: float = 0.05) -> list:
    if not HAS_GUDHI:
        return []
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    pairs = st.persistence_pairs()
    boundary_edges = []
    for birth_simplex, death_simplex in pairs:
        if len(birth_simplex) == 2:
            birth_time = st.filtration(birth_simplex)
            death_time = st.filtration(death_simplex) if len(death_simplex) > 0 else 1.0
            persistence = death_time - birth_time
            if persistence >= min_persistence:
                u, v = birth_simplex
                boundary_edges.append({
                    'edge': (words[u], words[v]),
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

def evaluate_bridge_quality(edges: list, freq_base: dict, freq_future: dict) -> dict:
    results = {'total': 0, 'growing': 0, 'emerging': 0, 'avg_growth': 0.0}
    growth_rates = []
    for item in edges:
        # Handle dict or tuple format
        if isinstance(item, dict):
            w1, w2 = item['edge']
        else:
            w1, w2 = item[0], item[1] # Assumes tuple (w1, w2, score) or (w1, w2)
            
        f1_b = freq_base.get(w1, 0)
        f2_b = freq_base.get(w2, 0)
        f1_f = freq_future.get(w1, 0)
        f2_f = freq_future.get(w2, 0)
        
        results['total'] += 1
        
        # Growing: Both grew (or stayed positive)
        g1 = f1_f - f1_b
        g2 = f2_f - f2_b
        if (f1_f > f1_b or (f1_b>0 and f1_f >= f1_b)) and (f2_f > f2_b or (f2_b>0 and f2_f >= f2_b)):
             # Relaxed definition: if they strictly increase or maintain high relevance?
             # Let's match original script: g1 > 0 and g2 > 0 check might be too strict if 0->0.
             # Original: if g1 > 0 and g2 > 0: results['growing'] += 1
             pass
        
        if (f1_f > f1_b) and (f2_f > f2_b):
             results['growing'] += 1
             
        # Emerging/Integrated: One grew significantly (>50% increase) or appeared from 0
        is_emerging = False
        if (f1_b > 0 and f1_f/f1_b > 1.5) or (f2_b > 0 and f2_f/f2_b > 1.5):
            is_emerging = True
        elif (f1_b == 0 and f1_f > 0.5) or (f2_b == 0 and f2_f > 0.5):
            is_emerging = True
            
        if is_emerging:
            results['emerging'] += 1
            
        growth_rates.append(g1 + g2)
        
    if growth_rates:
        results['avg_growth'] = np.mean(growth_rates)
    return results

# --- NEW METRIC FUNCTIONS ---

def calculate_local_metrics(G: nx.Graph, words: list, top_n: int = 50):
    edges = []
    for u, v in G.edges():
        # Common Neighbors
        cn = len(list(nx.common_neighbors(G, u, v)))
        
        # Jaccard
        nu = set(G.neighbors(u))
        nv = set(G.neighbors(v))
        union = len(nu.union(nv))
        jaccard = len(nu.intersection(nv)) / union if union > 0 else 0.0
        
        # ECC
        # Definition: |N(u) n N(v)| / min(du-1, dv-1)
        # Note: If du=1 or dv=1, denominator is 0. 
        du = G.degree(u)
        dv = G.degree(v)
        denom = min(du - 1, dv - 1)
        ecc = 0.0
        if denom > 0:
            ecc = cn / denom
        elif denom == 0:
            ecc = 0.0 # Or 1.0? If they are connected and have no other neighbors...
                      # Ideally, if they are fully connected (clique of 2), it's high clustering?
                      # But we are looking for *holes*. 
                      # Low ECC = Hole.
                      # If denom=0, they literally can't share neighbors? 
                      # Let's stick to standard def. If denom <=0, treat as 0 for safety.
        
        edges.append({
            'edge': (words[u], words[v]),
            'cn': cn,
            'jaccard': jaccard,
            'ecc': ecc
        })
        
    # Rank Ascending (Low values = Bridges)
    # Filter out 0? No, 0 is the "most bridge-like" (no common neighbors).
    
    # CN
    edges_cn = sorted(edges, key=lambda x: (x['cn'], x['jaccard'])) # Break ties with Jaccard
    top_cn = edges_cn[:top_n]
    
    # Jaccard
    edges_jac = sorted(edges, key=lambda x: (x['jaccard'], x['cn']))
    top_jac = edges_jac[:top_n]
    
    # ECC
    edges_ecc = sorted(edges, key=lambda x: (x['ecc'], x['cn']))
    top_ecc = edges_ecc[:top_n]
    
    return top_cn, top_jac, top_ecc

def run_metrics_comparison(base_year=2018, future_year=2024, top_n=50):
    print(f"\n--- Analysis: {base_year} -> {future_year} ---")
    
    # 1. Load Data
    model = load_word2vec_model(base_year)
    words = get_vocabulary(model, min_count=5)
    
    # Filter specific stopwords or take top 500 frequent for speed/relevance
    # Similar to tda_baseline_comparison
    if len(words) > 500:
        word_counts = [(w, model.wv.get_vecattr(w, "count")) for w in words]
        word_counts.sort(key=lambda x: -x[1])
        words = [w for w, c in word_counts[:500]]
    
    dist_matrix = compute_distance_matrix(words, model)
    G = build_similarity_graph(dist_matrix, words, threshold=0.5)
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # 2. Calculate Local Metrics
    top_cn, top_jac, top_ecc = calculate_local_metrics(G, words, top_n)
    
    # 3. Calculate H1
    h1_edges = get_h1_boundary_edges(dist_matrix, words)
    top_h1 = h1_edges[:top_n]
    
    # 4. Evaluate
    freq_base = load_future_frequency(base_year)
    freq_future = load_future_frequency(future_year)
    
    res_cn = evaluate_bridge_quality(top_cn, freq_base, freq_future)
    res_jac = evaluate_bridge_quality(top_jac, freq_base, freq_future)
    res_ecc = evaluate_bridge_quality(top_ecc, freq_base, freq_future)
    res_h1 = evaluate_bridge_quality(top_h1, freq_base, freq_future)
    
    return {
        'CN': res_cn,
        'Jaccard': res_jac,
        'ECC': res_ecc,
        'H1': res_h1
    }

if __name__ == "__main__":
    windows = [2012, 2014, 2016, 2018]
    agg = defaultdict(lambda: defaultdict(list))
    
    print(f"{'Method':<20} {'Growing':<10} {'Emerging':<10}")
    
    for year in windows:
        future = year + 6
        results = run_metrics_comparison(year, future)
        
        print(f"\nWindow Results ({year}):")
        for method, res in results.items():
            grow_pct = res['growing'] / res['total'] * 100 if res['total'] else 0
            emg_pct = res['emerging'] / res['total'] * 100 if res['total'] else 0
            agg[method]['growing'].append(grow_pct)
            agg[method]['emerging'].append(emg_pct)
            print(f"{method:<20} {grow_pct:5.1f}%    {emg_pct:5.1f}%")
            
    print("\n" + "="*60)
    print("FINAL AGGREGATE RESULTS (Mean +/- Std)")
    print("="*60)
    print(f"{'Method':<20} {'Growing Pairs':<20} {'Integrated Pairs':<20}")
    
    for method in ['CN', 'Jaccard', 'ECC', 'H1']:
        g_mean = np.mean(agg[method]['growing'])
        g_std = np.std(agg[method]['growing'])
        e_mean = np.mean(agg[method]['emerging'])
        e_std = np.std(agg[method]['emerging'])
        
        print(f"{method:<20} {g_mean:4.1f}% ± {g_std:4.1f}%    {e_mean:4.1f}% ± {e_std:4.1f}%")
