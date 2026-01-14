"""
Compute Precision@50 for hard subset (common neighbors = 0)
"""

import json
import numpy as np
import networkx as nx
from pathlib import Path
from collections import defaultdict
from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "slices"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
RESULTS_DIR = PROJECT_ROOT / "results" / "revised_evaluation"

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

def build_knn_graph(dist_matrix: np.ndarray, words: List[str], k: int = 15) -> nx.Graph:
    """Build k-NN graph from distance matrix."""
    G = nx.Graph()
    G.add_nodes_from(range(len(words)))
    
    for i in range(len(words)):
        # Get k nearest neighbors (excluding self)
        neighbors = np.argsort(dist_matrix[i])[1:k+1]
        for j in neighbors:
            if dist_matrix[i, j] < np.inf:
                G.add_edge(i, j, weight=dist_matrix[i, j])
    
    return G

def load_cooccurrence_data(year: int, words: List[str]) -> Dict[Tuple[str, str], int]:
    """Load co-occurrence counts for word pairs in given year."""
    word_set = set(words)
    cooc_counts = defaultdict(int)
    
    corpus_path = CORPUS_DIR / f"{year}.txt"
    if not corpus_path.exists():
        return cooc_counts
    
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            text = line.strip().lower()
            if not text:
                continue
            paper_words = set(w.strip('.,;:()') for w in text.split() 
                            if w.strip('.,;:()') in word_set)
            for w1, w2 in combinations(sorted(paper_words), 2):
                pair = (min(w1, w2), max(w1, w2))
                cooc_counts[pair] += 1
    
    return cooc_counts

def filter_hard_subset(edges: List[Tuple[str, str]], G: nx.Graph, word_to_idx: Dict[str, int]) -> List[Tuple[str, str]]:
    """Filter edges where common neighbors = 0."""
    hard_edges = []
    for w1, w2 in edges:
        if w1 not in word_to_idx or w2 not in word_to_idx:
            continue
        u = word_to_idx[w1]
        v = word_to_idx[w2]
        
        try:
            neighbors_u = set(G.neighbors(u))
            neighbors_v = set(G.neighbors(v))
            cn = len(neighbors_u & neighbors_v)
            if cn == 0:
                hard_edges.append((w1, w2))
        except (nx.NetworkXError, KeyError):
            continue
    
    return hard_edges

def evaluate_integration(edges: List[Tuple[str, str]], future_year: int, words: List[str], integration_threshold: int = 5) -> float:
    """Evaluate integration rate (Precision@50)."""
    if len(edges) == 0:
        return 0.0
    
    cooc_future = load_cooccurrence_data(future_year, words)
    integrated = 0
    
    for w1, w2 in edges:
        pair = (min(w1, w2), max(w1, w2))
        cooc_count = cooc_future.get(pair, 0)
        if cooc_count >= integration_threshold:
            integrated += 1
    
    return (integrated / len(edges)) * 100.0

def main():
    # Load multi-window evaluation results
    results_path = RESULTS_DIR / "multi_window_evaluation.json"
    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    hard_subset_results = {
        "window_results": [],
        "aggregated": {}
    }
    
    method_names = {
        "semantic_under_cooc": "Semantic × Under-cooccurrence",
        "link_prediction": "Link Prediction (AA+RA)",
        "louvain_cross": "Louvain Cross-Edges",
        "h1_bridges": "$H_1$ Boundary (Ours)"
    }
    
    aggregated_precisions = {method: [] for method in method_names.keys()}
    
    for window in data["window_results"]:
        base_year = window["base_year"]
        future_year = window["future_year"]
        
        print(f"\nProcessing {base_year} -> {future_year}...")
        
        # Load model and build graph
        model = load_word2vec_model(base_year)
        words = get_vocabulary(model, min_count=5)
        
        if len(words) > 500:
            word_counts = [(w, model.wv.get_vecattr(w, "count")) for w in words]
            word_counts.sort(key=lambda x: -x[1])
            words = [w for w, c in word_counts[:500]]
        
        dist_matrix = compute_distance_matrix(words, model)
        G = build_knn_graph(dist_matrix, words, k=15)
        word_to_idx = {w: i for i, w in enumerate(words)}
        
        window_result = {
            "base_year": base_year,
            "future_year": future_year,
            "methods": {}
        }
        
        for method_key, method_display in method_names.items():
            if method_key not in window["methods"]:
                continue
            
            edges = window["methods"][method_key]["edges"]
            # Filter to hard subset (CN = 0)
            hard_edges = filter_hard_subset(edges, G, word_to_idx)
            
            if len(hard_edges) == 0:
                precision = 0.0
            else:
                # Take top 50 from hard subset
                hard_edges_top50 = hard_edges[:50]
                precision = evaluate_integration(hard_edges_top50, future_year, words, integration_threshold=5)
            
            window_result["methods"][method_key] = {
                "hard_subset_count": len(hard_edges),
                "precision_at_50": precision
            }
            
            aggregated_precisions[method_key].append(precision)
            
            print(f"  {method_display}: {len(hard_edges)} hard edges, Precision@50 = {precision:.2f}%")
        
        hard_subset_results["window_results"].append(window_result)
    
    # Compute aggregated statistics
    print("\n" + "="*70)
    print("Aggregated Results (Mean Precision@50 over windows):")
    print("="*70)
    
    for method_key, method_display in method_names.items():
        if method_key not in aggregated_precisions or len(aggregated_precisions[method_key]) == 0:
            continue
        
        precisions = aggregated_precisions[method_key]
        mean_precision = np.mean(precisions)
        std_precision = np.std(precisions)
        ci_lower = np.percentile(precisions, 2.5)
        ci_upper = np.percentile(precisions, 97.5)
        
        hard_subset_results["aggregated"][method_key] = {
            "mean": float(mean_precision),
            "std": float(std_precision),
            "ci_lower": float(ci_lower),
            "ci_upper": float(ci_upper),
            "values": [float(p) for p in precisions]
        }
        
        print(f"{method_display}: {mean_precision:.2f}% [{ci_lower:.2f}%, {ci_upper:.2f}%]")
    
    # Save results
    output_path = RESULTS_DIR / "hard_subset_precision.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(hard_subset_results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")

if __name__ == "__main__":
    from itertools import combinations
    main()


