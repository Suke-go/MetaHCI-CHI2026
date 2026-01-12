
"""
Sensitivity Analysis for Topological Bridges
============================================
Checks the stability of detected H1 bridges against the persistence threshold parameter.
Iterates threshold pi from 0.00 to 0.10 and tracks:
1. Number of Bridges (Betti-1)
2. Jaccard Similarity of Bridge Edges between pi and pi + delta
"""

import numpy as np
import gudhi
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import json
from pathlib import Path
from h1_null_model import load_word2vec_model, get_vocabulary, compute_distance_matrix

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

def get_bridge_edges(st, min_persistence, words):
    """
    Extracts the set of birth edges for H1 features with persistence >= min_persistence.
    """
    pairs = st.persistence_pairs()
    bridges = set()
    
    for birth_simplex, death_simplex in pairs:
        # Check if it's an H1 feature (birth dimension 1 -> 2 vertices)
        if len(birth_simplex) == 2:
            birth_time = st.filtration(birth_simplex)
            death_time = st.filtration(death_simplex) if len(death_simplex) > 0 else 1.0 # Infinite death handling
            
            persistence = death_time - birth_time
            
            if persistence >= min_persistence:
                u, v = birth_simplex
                # Store as sorted word pair
                w_u = words[u]
                w_v = words[v]
                edge = tuple(sorted((w_u, w_v)))
                bridges.add(edge)
                
    return bridges

def run_sensitivity_analysis(year=2020, n_words=300):
    print(f"Running Sensitivity Analysis for Year {year} (Top {n_words} words)...")
    
    # 1. Load Data
    model = load_word2vec_model(year)
    words = get_vocabulary(model, min_count=5)
    
    # Filter top N words for speed/relevance
    if len(words) > n_words:
        word_counts = [(w, model.wv.get_vecattr(w, "count")) for w in words]
        word_counts.sort(key=lambda x: -x[1])
        words = [w for w, c in word_counts[:n_words]]
        
    dist_matrix = compute_distance_matrix(words, model)
    
    # 2. Compute Persistence (Once)
    print("Computing Persistence...")
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    
    # 3. Iterate Thresholds
    thresholds = np.linspace(0.00, 0.15, 31) # 0.00, 0.005, 0.01, ... 0.15
    results = []
    
    prev_bridges = None
    prev_thresh = None
    
    print("Iterating Thresholds...")
    for i, t in enumerate(thresholds):
        current_bridges = get_bridge_edges(st, t, words)
        n_bridges = len(current_bridges)
        
        jaccard_prev = 0.0
        stability_label = "Unstable"
        
        if prev_bridges is not None:
            # Jaccard calc
            union = len(prev_bridges.union(current_bridges))
            intersection = len(prev_bridges.intersection(current_bridges))
            if union > 0:
                jaccard_prev = intersection / union
            else:
                jaccard_prev = 1.0 # Both empty
                
        # Heuristic stability check
        if jaccard_prev > 0.9:
            stability_label = "Very Stable"
        elif jaccard_prev > 0.75:
            stability_label = "Stable"
            
        record = {
            "threshold": t,
            "n_bridges": n_bridges,
            "jaccard_w_prev": jaccard_prev,
            "stability": stability_label
        }
        results.append(record)
        
        prev_bridges = current_bridges
        prev_thresh = t
        
        if i % 5 == 0:
            print(f"  t={t:.3f}: {n_bridges} bridges, Jaccard={jaccard_prev:.2f}")

    # 4. Save and Plot
    df = pd.DataFrame(results)
    print("\nAnalysis Complete. Saving results...")
    
    # Save JSON
    with open(OUTPUT_DIR / "sensitivity_analysis.json", "w") as f:
        json.dump(results, f, indent=2)
        
    # Plot
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    color = 'tab:blue'
    ax1.set_xlabel('Persistence Threshold (π)')
    ax1.set_ylabel('Number of Detected Bridges', color=color)
    ax1.plot(df['threshold'], df['n_bridges'], color=color, marker='o', label="Count")
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, alpha=0.3)
    
    ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis
    color = 'tab:orange'
    ax2.set_ylabel('Jaccard Similarity (vs Previous Step)', color=color)  # we already handled the x-label with ax1
    ax2.plot(df['threshold'], df['jaccard_w_prev'], color=color, linestyle='--', marker='x', label="Stability")
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.set_ylim(0, 1.1)
    
    # Highlight our chosen threshold
    plt.axvline(x=0.05, color='green', linestyle=':', label="Selected π=0.05")
    
    plt.title(f"Sensitivity Analysis: Bridge Stability vs Threshold ({year})")
    fig.tight_layout()  # otherwise the right y-label is slightly clipped
    plt.savefig(FIGURES_DIR / "sensitivity_analysis.png")
    
    print(f"Figure saved to {FIGURES_DIR / 'sensitivity_analysis.png'}")
    
    return df

if __name__ == "__main__":
    run_sensitivity_analysis()
