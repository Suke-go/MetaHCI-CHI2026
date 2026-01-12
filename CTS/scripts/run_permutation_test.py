"""
Permutation Test for H1 Residual Specificity.

This script tests the hypothesis:
H0: The high H1 residuals observed in specific clusters (like Ubicomp/AI) are
    indistinguishable from random vocabulary sets of the same size.

Method:
1. Load the observed H1 residuals (from plot_deconfounded_h1.py).
2. For each cluster and year:
    a. Get the true vocabulary size N.
    b. Randomly sample N words from the *global* vocabulary (null model).
    c. Compute H1 for this random set.
    d. Repeat K=100 times to build a null distribution.
    e. Calculate p-value: P(Null_H1 >= Observed_H1).
3. Output a "Forensic Rigor" plot showing Observed vs Null distributions.
"""

import json
import logging
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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

def compute_h1(words: list, model) -> float:
    """Compute H1 complexity for a given list of words."""
    valid_words = [w for w in words if w in model.wv]
    if len(valid_words) < 3:
        return 0.0
    
    vectors = np.array([model.wv[w] for w in valid_words])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = vectors / norms
    
    dist_matrix = squareform(pdist(normalized, metric='cosine'))
    
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    
    pairs = st.persistence_pairs()
    
    h1_lifetimes = []
    for birth, death in pairs:
        if len(birth) == 2:
            d = st.filtration(death) if len(death) > 0 else 1.0
            b = st.filtration(birth)
            h1_lifetimes.append(d - b)
            
    return np.mean(h1_lifetimes) if h1_lifetimes else 0.0

def run_permutation_test(
    clusters_path: Path,
    models_dir: Path,
    output_dir: Path,
    target_clusters: list[str] = ["cluster_1", "cluster_19", "cluster_6"], # AI, Ubicomp, Algo
    years: list[int] = [1996, 2010, 2024],
    n_permutations: int = 50
):
    output_dir.mkdir(parents=True, exist_ok=True)
    clusters = load_clusters(clusters_path)
    
    results = []
    
    for year in years:
        logger.info(f"Processing Year {year}...")
        model_path = models_dir / f"{year}.model"
        if not model_path.exists():
            continue
        model = Word2Vec.load(str(model_path))
        all_vocab = list(model.wv.index_to_key)
        
        for c_name in target_clusters:
            if c_name not in clusters:
                continue
                
            # 1. Observed Stats
            c_words = clusters[c_name]["words"]
            obs_n = len([w for w in c_words if w in model.wv])
            if obs_n < 10:
                continue
                
            obs_h1 = compute_h1(c_words, model)
            
            # 2. Null Distribution
            null_h1s = []
            for _ in range(n_permutations):
                random_words = random.sample(all_vocab, obs_n)
                null_h1 = compute_h1(random_words, model)
                null_h1s.append(null_h1)
            
            # 3. P-value (One-tailed: Observed > Null)
            # We want to see if structure is HIGHER than random
            p_val = np.mean(np.array(null_h1s) >= obs_h1)
            
            # 4. Z-score
            null_mean = np.mean(null_h1s)
            null_std = np.std(null_h1s)
            z_score = (obs_h1 - null_mean) / (null_std + 1e-9)
            
            results.append({
                "year": year,
                "cluster": c_name,
                "obs_h1": obs_h1,
                "null_mean": null_mean,
                "null_std": null_std,
                "z_score": z_score,
                "p_value": p_val,
                "null_dist": null_h1s
            })
            
            logger.info(f"  {c_name}: Obs={obs_h1:.3f}, Null_Mean={null_mean:.3f}, Z={z_score:.2f}, p={p_val:.3f}")

    # Plotting
    plot_results(results, output_dir)
    return results

def plot_results(results, output_dir):
    df = pd.DataFrame(results)
    
    # Z-Score Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x='year', y='z_score', hue='cluster', palette='viridis')
    plt.axhline(1.96, color='red', linestyle='--', label='p < 0.05 (Sig.)')
    plt.axhline(-1.96, color='red', linestyle='--')
    plt.title("Statistical Significance of Topological Complexity (Observed vs Null)")
    plt.ylabel("Z-Score (Std Devs from Null Mean)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "permutation_z_scores.png")
    
    # Print Table
    print("\n--- PERMUTATION TEST RESULTS ---")
    print(df[['year', 'cluster', 'obs_h1', 'null_mean', 'z_score', 'p_value']].to_markdown(index=False))

if __name__ == "__main__":
    run_permutation_test(
        Path("results/topology/topic_clusters_data_driven.json"),
        Path("models/slices"),
        Path("results/figures/forensics")
    )
