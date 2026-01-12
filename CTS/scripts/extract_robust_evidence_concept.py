"""
Extract "Concept-Only" Robust Evidence.

This script applies an aggressive "Anti-Verb/Adjective" blocklist 
to force the topological analysis to focus on Nouns/Concepts.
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

# Aggressive Blocklist: Research verbs, adverbs, adjectives
BLOCKLIST = {
    # Verbs (Research Actions)
    "tested", "analyzed", "assessed", "evaluated", "proposed", "based",
    "used", "using", "found", "showed", "observed", "performed", "conducted",
    "compared", "measured", "designed", "created", "built", "implemented",
    "studied", "investigated", "explored", "demonstrated", "indicated",
    "suggested", "revealed", "provided", "generated", "produced", "developed",
    "applied", "presented", "described", "discussed", "reported", "examined",
    "reviewed", "looked", "attempted", "prompted", "interacted", "responded",
    "rated", "viewed", "functioned", "supposed", "recommended", "treated",
    "accepted", "challenged", "chose", "believed", "appreciated", "encouraged",
    "affected", "influenced", "assigned", "matched", "selected", "determined",
    "achieved", "accomplished", "done", "formed", "brought", "raised",
    "impacted", "shaped", "linked", "mapped", "represented", "carried",
    "completed", "exposed", "randomly", "strategically", "managed", "tied",
    "aligned", "closely", "identically", "typically", "specifically",
    "experimentally", "statistically", "significantly", "manually", "automatically",
    "virtually", "physically", "visually", "auditorily", "verbally", "socially",
    
    # Adjectives/Adverbs (Generic Qualifiers)
    "significant", "high", "low", "different", "similar", "large", "small",
    "new", "novel", "existing", "potential", "possible", "important", "simple",
    "complex", "effective", "efficient", "useful", "usable", "reliable",
    "accurate", "robust", "stable", "generic", "specific", "average", "mean",
    "total", "multiple", "single", "first", "second", "third", "main", "major",
    "primary", "secondary", "various", "several", "many", "much", "more", "less",
    "better", "worse", "best", "worst", "greater", "fewer", "higher", "lower",
    "early", "late", "recent", "past", "future", "current", "present"
}

# Keepers (Noun-like concepts we absolutely want if present)
# Using suffix heuristics or manual list for key concepts if needed, 
# but rely mainly on blocklist first for scalability.

def load_clusters(path: Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        return data.get("clusters", data)

def compute_cycle_stability(
    words: list, model, n_bootstrap: int = 20, subsample_ratio: float = 0.8
) -> float:
    vectors = np.array([model.wv[w] for w in words])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized_vectors = vectors / norms
    
    dist_matrix = squareform(pdist(normalized_vectors, metric='cosine'))
    
    # Ground truth (full set) - top feature birth
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    pairs = st.persistence_pairs()
    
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
    k = max(3, int(n * subsample_ratio)) # Ensure at least 3 words
    
    for _ in range(n_bootstrap):
        try:
            indices = sorted(random.sample(range(n), k))
            sub_dist = dist_matrix[np.ix_(indices, indices)]
            sub_rips = gudhi.RipsComplex(distance_matrix=sub_dist, max_edge_length=1.0)
            sub_st = sub_rips.create_simplex_tree(max_dimension=2)
            sub_st.compute_persistence()
            sub_pairs = sub_st.persistence_pairs()
            
            found = False
            for birth, death in sub_pairs:
                if len(birth) == 2:
                    u, v = indices[birth[0]], indices[birth[1]]
                    edge = tuple(sorted((u, v)))
                    if edge == target_edge:
                        found = True
                        break
            if found:
                count += 1
        except:
            pass
            
    return count / n_bootstrap

def extract_concept_cycles(
    clusters_path: Path,
    models_dir: Path,
    target_cluster: str,
    years: list[int]
):
    clusters = load_clusters(clusters_path)
    if target_cluster not in clusters:
        logger.error(f"Cluster {target_cluster} not found")
        return

    results = {}
    
    for year in years:
        logger.info(f"Analyzing {target_cluster} for {year}")
        
        movie_path = models_dir / f"{year}.model"
        if not movie_path.exists():
            continue
        model = Word2Vec.load(str(movie_path))
        
        all_words = clusters[target_cluster]["words"]
        
        # Aggressive Filtering
        valid_words = [w for w in all_words if w in model.wv and w not in BLOCKLIST]
        
        if len(valid_words) < 3:
            logger.warning("Too few words after filtering.")
            continue
            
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
        
        # Top 3 Features
        h1_features = []
        for birth, death in pairs:
            if len(birth) == 2:
                death_time = st.filtration(death) if len(death) > 0 else 1.0
                birth_time = st.filtration(birth)
                h1_features.append({
                    "edge": birth,
                    "birth": birth_time,
                    "persistence": death_time - birth_time
                })
        
        h1_features.sort(key=lambda x: x["persistence"], reverse=True)
        
        top_cycles = []
        for feat in h1_features[:3]:
            u_idx, v_idx = feat["edge"]
            
            # Sub-graph extraction
            G = nx.Graph()
            rows, cols = np.where(dist_matrix < feat["birth"]) 
            for r, c in zip(rows, cols):
                if r < c:
                    G.add_edge(r, c, weight=dist_matrix[r, c])
                    
            try:
                path = nx.shortest_path(G, source=u_idx, target=v_idx, weight='weight')
                cycle_words = [valid_words[i] for i in path]
                stability = compute_cycle_stability(cycle_words, model)
                top_cycles.append({
                    "words": cycle_words,
                    "stability": stability
                })
            except nx.NetworkXNoPath:
                pass
        
        results[year] = top_cycles
        
    return results

if __name__ == "__main__":
    clusters_path = Path("results/topology/topic_clusters_data_driven.json")
    models_dir = Path("models/slices")
    
    results = extract_concept_cycles(clusters_path, models_dir, "cluster_1", [1996, 2024])
    
    print("\n--- ROBUST CONCEPT CYCLES ---")
    for year, cycles in results.items():
        print(f"\nYEAR: {year}")
        for i, c in enumerate(cycles):
            print(f"Cycle {i+1} (Stability: {c['stability']:.2f}): {c['words']}")
    
    # Save results
    with open("results/concept_cycles.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
