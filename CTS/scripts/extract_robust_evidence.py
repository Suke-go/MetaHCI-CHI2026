"""
Extract Robust Topological Evidence for CHI.

Features:
1. Stopword Filtering: Removes generic academic verbs to reveal domain-specific topology.
2. Stability Check: Uses bootstrap subsampling to estimate cycle persistence.
3. Paper Grounding: Finds real CHI papers that substantiate the semantic connections.
"""

import json
import logging
import random
import numpy as np
import networkx as nx
from pathlib import Path
from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform
import gudhi

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

# CHI specific stop-words (generic academic terms)
GENERIC_STOPWORDS = {
    "tested", "analyzed", "assessed", "evaluated", "proposed", "based",
    "used", "using", "paper", "study", "results", "data", "method",
    "approach", "significant", "difference", "user", "participants",
    "discussion", "conclusion", "future", "work", "time", "number",
    "found", "showed", "observed", "performed", "conducted", "compared",
    "participant", "condition", "conditions", "experiment", "experimental",
    "analysis", "measure", "measures", "measured", "task", "tasks",
    "error", "errors", "system", "systems", "design", "designed",
    "result", "effect", "effects", "mean", "average", "total",
    "high", "low", "different", "similar", "research", "understanding",
    "implication", "implications", "inform", "informing", "identify", "identified",
    "carried", "completed", "assigned", "matched", "selected", "determined",
    "achieved", "accomplished", "done", "formed", "brought", "raised",
    "impacted", "shaped", "linked", "mapped", "represented", "influenced",
    "affected", "encouraged", "appreciated", "believed", "chose", "challenged",
    "accepted", "treated", "functioned", "supposed", "recommended", "viewed"
}

def load_clusters(path: Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        return data.get("clusters", data)

def load_papers(corpus_path: Path) -> list:
    papers = []
    if corpus_path.exists():
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    papers.append(json.loads(line))
                except:
                    continue
    return papers

def find_supporting_papers(cycle_words: list, papers: list, limit: int = 3):
    """Find papers that contain at least 2 adjacent words from the cycle."""
    supporting = []
    
    # Create pairs from cycle
    pairs = []
    for i in range(len(cycle_words)):
        w1 = cycle_words[i]
        w2 = cycle_words[(i + 1) % len(cycle_words)]
        pairs.append({w1, w2})
    
    for paper in papers:
        # Check text (title + abstract if available)
        text = (paper.get("title", "") + " " + paper.get("abstract", "")).lower()
        
        # Check for pair co-occurrence
        for pair in pairs:
            if all(w in text for w in pair):
                supporting.append({
                    "title": paper.get("title", "Unknown"),
                    "year": paper.get("year", "Unknown"),
                    "pair": list(pair)
                })
                break # Count paper once
        
        if len(supporting) >= limit:
            break
            
    return supporting

def compute_cycle_stability(
    words: list, model, n_bootstrap: int = 20, subsample_ratio: float = 0.8
) -> float:
    """
    Estimate stability of H1 features for this word set.
    For simplicity, we check how often H1 features *of any kind* persist 
    formed by these words, or specific high-persistence check. 
    Here we return the frequency that the top H1 feature involves words from our list.
    """
    vectors = np.array([model.wv[w] for w in words])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized_vectors = vectors / norms
    
    dist_matrix = squareform(pdist(normalized_vectors, metric='cosine'))
    
    # Ground truth (full set)
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    pairs = st.persistence_pairs()
    
    # Identify birth edge of max persistence feature
    max_pers = 0
    target_edge = None
    for birth, death in pairs:
        if len(birth) == 2:
            p = (st.filtration(death) if len(death) > 0 else 1.0) - st.filtration(birth)
            if p > max_pers:
                max_pers = p
                target_edge = tuple(sorted(birth))
                
    if not target_edge:
        return 0.0

    # Bootstrap
    count = 0
    n = len(words)
    k = int(n * subsample_ratio)
    
    for _ in range(n_bootstrap):
        # Subsample indices
        indices = sorted(random.sample(range(n), k))
        
        # New filtered distance matrix
        sub_dist = dist_matrix[np.ix_(indices, indices)]
        
        # Compute persistence
        sub_rips = gudhi.RipsComplex(distance_matrix=sub_dist, max_edge_length=1.0)
        sub_st = sub_rips.create_simplex_tree(max_dimension=2)
        sub_st.compute_persistence()
        sub_pairs = sub_st.persistence_pairs()
        
        # Check if "similar" feature exists
        # We check if an edge between original words (u, v) exists in top features
        # We map indices back to original
        found = False
        for birth, death in sub_pairs:
            if len(birth) == 2:
                # Map back to original indices
                u, v = indices[birth[0]], indices[birth[1]]
                edge = tuple(sorted((u, v)))
                
                # If this edge matches our target edge (or is very close in persistence)
                if edge == target_edge:
                    found = True
                    break
        
        if found:
            count += 1
            
    return count / n_bootstrap

def compute_word_specificity(clusters: dict) -> dict:
    """Count how many clusters each word appears in."""
    word_counts = {}
    for c_name, c_data in clusters.items():
        for w in c_data["words"]:
            word_counts[w] = word_counts.get(w, 0) + 1
    return word_counts

def extract_robust_cycles(
    clusters_path: Path,
    models_dir: Path,
    corpus_dir: Path,
    target_cluster: str,
    years: list[int],
    max_cluster_frequency: int = 3  # Word must appear in <= 3 clusters
):
    clusters = load_clusters(clusters_path)
    if target_cluster not in clusters:
        logger.error(f"Cluster {target_cluster} not found")
        return

    # Compute specificity
    global_freq = compute_word_specificity(clusters)

    results = {}
    
    for year in years:
        logger.info(f"Analyzing {target_cluster} for {year}")
        
        # Load Model
        model_path = models_dir / f"{year}.model"
        if not model_path.exists():
            continue
        model = Word2Vec.load(str(model_path))
        
        # Get Words & Filter by Specificity
        all_words = clusters[target_cluster]["words"]
        
        # Filter: In Model + Not Stopword + High Specificity
        valid_words = []
        for w in all_words:
            if w in model.wv and w not in GENERIC_STOPWORDS:
                if global_freq.get(w, 99) <= max_cluster_frequency:
                    valid_words.append(w)
        
        logger.info(f"Filtering: {len(all_words)} -> {len(valid_words)} words (Specificity <= {max_cluster_frequency})")
        
        if len(valid_words) < 3:
            logger.warning("Too few words after filtering.")
            continue
            
        # Compute Distance & Persistence
        vectors = np.array([model.wv[w] for w in valid_words])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = vectors / norms
        dists = pdist(normalized, metric='cosine')
        dist_matrix = squareform(dists)
        
        rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
        st = rips.create_simplex_tree(max_dimension=2)
        st.compute_persistence()
        
        pairs = st.persistence_pairs()
        
        # Find Top Feature
        h1_features = []
        for birth, death in pairs:
            if len(birth) == 2:
                if len(death) == 0:
                    death_time = 1.0 
                else:
                    death_time = st.filtration(death)
                birth_time = st.filtration(birth)
                persistence = death_time - birth_time
                h1_features.append({
                    "edge": birth,
                    "birth": birth_time,
                    "persistence": persistence
                })
        
        h1_features.sort(key=lambda x: x["persistence"], reverse=True)
        if not h1_features:
            continue
            
        top_feat = h1_features[0]
        u_idx, v_idx = top_feat["edge"]
        
        # Extract Cycle (Sub-level Set)
        epsilon = top_feat["birth"] - 1e-6
        G = nx.Graph()
        G.add_nodes_from(range(len(valid_words)))
        rows, cols = np.where(dist_matrix < top_feat["birth"]) # Strictly less than birth
        for r, c in zip(rows, cols):
            if r < c:
                G.add_edge(r, c, weight=dist_matrix[r, c])
                
        try:
            path = nx.shortest_path(G, source=u_idx, target=v_idx, weight='weight')
            cycle_words = [valid_words[i] for i in path]
        except nx.NetworkXNoPath:
            cycle_words = [valid_words[u_idx], valid_words[v_idx]] # Fallback
            
        # Stability Check
        stability = compute_cycle_stability(valid_words, model)
        
        # Paper Grounding
        corpus_file = corpus_dir / f"{year}.jsonl"
        papers = load_papers(corpus_file)
        supporting_papers = find_supporting_papers(cycle_words, papers)
        
        results[year] = {
            "cycle": cycle_words,
            "stability": stability,
            "papers": supporting_papers
        }
        
    return results

def print_evidence(results):
    for year, data in results.items():
        print(f"\nYEAR: {year}")
        print("="*60)
        print(f"Cycle: {' <-> '.join(data['cycle'])} <-> {data['cycle'][0]}")
        print(f"Stability: {data['stability']:.2f}")
        print("Supporting Papers:")
        for p in data['papers']:
            print(f"  - [{p['year']}] {p['title']} (Matches: {p['pair']})")

if __name__ == "__main__":
    clusters_path = Path("results/topology/topic_clusters_data_driven.json")
    models_dir = Path("models/slices")
    corpus_dir = Path("data/raw/by_year")
    
    # Target: AI Cluster (Cluster 1)
    results = extract_robust_cycles(clusters_path, models_dir, corpus_dir, "cluster_1", [1996, 2024])
    print_evidence(results)
    
    # Save for plotting script
    with open("results/robust_evidence.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
