"""
Analyze micro-level semantic shifts for key clusters.

This script identifies how the local neighborhood of key terms within clusters
has changed over time (1996 -> 2010 -> 2024).
"""

import json
import logging
from pathlib import Path
from gensim.models import Word2Vec

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

def load_clusters(path: Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        return data.get("clusters", data)

def analyze_micro_shifts(
    clusters_path: Path,
    models_dir: Path,
    target_clusters: list[str],
    years: list[int] = [1996, 2010, 2024],
    top_n_neighbors: int = 5
):
    # Load clusters
    logger.info(f"Loading clusters from {clusters_path}")
    clusters = load_clusters(clusters_path)
    
    # Load models
    models = {}
    for year in years:
        model_path = models_dir / f"{year}.model"
        if model_path.exists():
            logger.info(f"Loading model for {year}")
            models[year] = Word2Vec.load(str(model_path))
        else:
            logger.warning(f"Model for {year} not found at {model_path}")
            
    # Analyze
    results = {}
    
    for cluster_name in target_clusters:
        if cluster_name not in clusters:
            continue
            
        logger.info(f"Analyzing {cluster_name}")
        cluster_info = clusters[cluster_name]
        representative_words = cluster_info.get("representative_words", [])[:5] # Top 5 representative words
        
        cluster_words = set(cluster_info["words"])
        
        results[cluster_name] = {}
        
        for word in representative_words:
            # Check if word exists in all models
            if not all(word in models[y].wv for y in models):
                continue
                
            word_shifts = {}
            for year in years:
                if year not in models: continue
                
                # Get nearest neighbors
                # We want neighbors that are ALSO in the cluster to see internal structure change
                # Or global neighbors to see external connections?
                # User wants "micro insights" -> Global neighbors show context better.
                neighbors = models[year].wv.most_similar(word, topn=20)
                
                # Filter to show most relevant (maybe mix of internal/external?)
                # Let's show raw nearest neighbors to see the "meaning"
                top_neighbors = [n[0] for n in neighbors[:top_n_neighbors]]
                word_shifts[year] = top_neighbors
            
            results[cluster_name][word] = word_shifts
            
    return results

def print_results(results):
    print("\n" + "="*60)
    print("MICRO-LEVEL SEMANTIC SHIFTS ANALYSIS")
    print("="*60)
    
    for cluster, words_data in results.items():
        print(f"\nCluster: {cluster}")
        print("-" * 40)
        
        for word, shifts in words_data.items():
            print(f"\n  Target Word: '{word}'")
            years = sorted(shifts.keys())
            for i in range(len(years)):
                y1 = years[i]
                neighbors = ", ".join(shifts[y1])
                print(f"    {y1}: [{neighbors}]")

if __name__ == "__main__":
    clusters_file = Path("results/topology/topic_clusters_data_driven.json")
    models_dir = Path("models/slices")
    
    # Target specific interesting clusters identified in macro analysis
    # cluster_19: Ubicomp (Consistent High Complexity)
    # cluster_1: AI (Recent Resurgence)
    # cluster_13: Social (Stable Backbone)
    targets = ["cluster_19", "cluster_1", "cluster_13", "cluster_8"] 
    
    shifts = analyze_micro_shifts(clusters_file, models_dir, targets)
    print_results(shifts)
