"""
Extract Representative Cycles (H1 Generators) for key clusters.

This script identifies the specific words that form the "topological loops"
responsible for high H1 complexity. It uses the standard heuristic:
1. Identify the birth edge (u, v) of a persistent H1 feature.
2. Find the shortest path between u and v in the sub-level set graph just before birth.
3. The cycle is formed by the edge (u, v) + the shortest path.
"""

import json
import logging
import numpy as np
import networkx as nx
from pathlib import Path
from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform
import gudhi

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

def load_clusters(path: Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        return data.get("clusters", data)

def extract_cycles(
    clusters_path: Path,
    models_dir: Path,
    target_clusters: list[str],
    year: int,
    top_k_cycles: int = 3
):
    # Load clusters
    logger.info(f"Loading clusters from {clusters_path}")
    clusters = load_clusters(clusters_path)
    
    # Load model
    model_path = models_dir / f"{year}.model"
    if not model_path.exists():
        logger.error(f"Model for {year} not found")
        return
        
    logger.info(f"Loading model for {year}")
    model = Word2Vec.load(str(model_path))
    
    results = {}
    
    for cluster_name in target_clusters:
        if cluster_name not in clusters:
            continue
            
        logger.info(f"Analyzing {cluster_name} in {year}")
        cluster_info = clusters[cluster_name]
        words = cluster_info["words"]
        
        # Filter words present in model
        valid_words = [w for w in words if w in model.wv]
        if len(valid_words) < 3:
            continue
            
        # Compute Distance Matrix
        # Using 1 - cosine similarity for consistency with bootstrap
        vectors = np.array([model.wv[w] for w in valid_words])
        # Normalize vectors for cosine distance
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # Avoid division by zero
        norms[norms == 0] = 1.0
        normalized_vectors = vectors / norms
        
        # SciPy pdist 'cosine' returns 1 - cos(theta)
        dists = pdist(normalized_vectors, metric='cosine')
        dist_matrix = squareform(dists)
        
        # Compute Persistence with Gudhi
        rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0) # max_edge usually < 1.0 for cosine
        st = rips.create_simplex_tree(max_dimension=2)
        st.compute_persistence()
        
        # Get H1 persistence pairs
        pairs = st.persistence_pairs()
        
        # Filter for H1 (dimension 1) and sort by persistence
        h1_features = []
        for birth_simplex, death_simplex in pairs:
            if len(birth_simplex) == 2: # Edge birth -> H1
                birth_time = st.filtration(birth_simplex)
                if len(death_simplex) == 0:
                    death_time = float('inf') # Should not happen with finite Rips max_edge
                    persistence = 1.0 - birth_time 
                else:
                    death_time = st.filtration(death_simplex)
                    persistence = death_time - birth_time
                
                h1_features.append({
                    "birth_edge": birth_simplex,
                    "birth_time": birth_time,
                    "death_time": death_time,
                    "persistence": persistence
                })
        
        # Sort by persistence descending
        h1_features.sort(key=lambda x: x["persistence"], reverse=True)
        
        top_features = h1_features[:top_k_cycles]
        cycle_words_list = []
        
        for feat in top_features:
            u_idx, v_idx = feat["birth_edge"]
            birth_time = feat["birth_time"]
            
            # Build graph with edges < birth_time
            # We use a slightly smaller epsilon to ensure the birth edge itself isn't included
            epsilon = birth_time - 1e-6
            
            # Create graph
            G = nx.Graph()
            G.add_nodes_from(range(len(valid_words)))
            
            # Add edges with weight < birth_time
            # We can use numpy to find these indices efficiently
            rows, cols = np.where(dist_matrix < birth_time) # Strictly less
            for r, c in zip(rows, cols):
                if r < c: # Upper triangle
                    G.add_edge(r, c, weight=dist_matrix[r, c])
            
            # Find shortest path
            try:
                path_indices = nx.shortest_path(G, source=u_idx, target=v_idx, weight='weight')
                
                # Reconstruct cycle: path + direct edge (u,v) (implicit)
                cycle_words = [valid_words[i] for i in path_indices]
                cycle_words_list.append(cycle_words)
                
            except nx.NetworkXNoPath:
                logger.warning("No path found - this implies birth edge connects two components. Should be H0, but appeared as H1 pair?")
                # Sometimes numerical precision issues with Gudhi?
                continue
                
        results[cluster_name] = cycle_words_list
        
    return results

def print_cycles(results, year):
    print(f"\nYEAR: {year}")
    print("="*60)
    
    for cluster, cycles in results.items():
        print(f"\nCluster: {cluster}")
        for i, cycle in enumerate(cycles):
            print(f"  Cycle {i+1}: {' <-> '.join(cycle)} <-> {cycle[0]}") # Close the loop

if __name__ == "__main__":
    clusters_file = Path("results/topology/topic_clusters_data_driven.json")
    models_dir = Path("models/slices")
    
    # Target Clusters
    targets = ["cluster_19", "cluster_1", "cluster_13"] # Ubicomp, AI, Social
    
    # Analyze 1996 ("Simple" / "Web") vs 2024 ("Complex" / "AI")
    for year in [1996, 2024]:
        cycles = extract_cycles(clusters_file, models_dir, targets, year)
        print_cycles(cycles, year)
