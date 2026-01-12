"""
Visualize Deconfounded H1 Complexity (Regression Analysis).

This script removes the effect of vocabulary size (n_words) on H1 complexity
using a log-linear regression: H1 ~ alpha + beta * log(n_words).
The residuals represent "Effective Loopiness" independent of size.
"""

import json
import logging
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
import pandas as pd
from gensim.models import Word2Vec
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

def load_cluster_words(path: Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        return data.get("clusters", data)

def gather_data(results_dir: Path, clusters_path: Path, models_dir: Path, years: list[int]) -> pd.DataFrame:
    """Gather H1 and n_words data for all clusters and years."""
    data_list = []
    
    # Load cluster definitions once
    cluster_defs = load_cluster_words(clusters_path)
    
    for year in years:
        # Load bootstrap results (H1)
        results_file = results_dir / f"bootstrap_stability_{year}.json"
        if not results_file.exists():
            continue
            
        with open(results_file, "r", encoding="utf-8") as f:
            h1_data = json.load(f)
            
        # Load model to count n_words
        model_path = models_dir / f"{year}.model"
        if model_path.exists():
            model = Word2Vec.load(str(model_path))
            model_vocab = set(model.wv.index_to_key)
        else:
            logger.warning(f"Model for {year} missing. Skipping n_words calculation.")
            model_vocab = set()

        for cluster, info in h1_data.items():
            h1 = info["h1_complexity"]["mean"]
            
            # Calculate n_words (vocabulary size in this slice)
            if cluster in cluster_defs:
                c_words = set(cluster_defs[cluster]["words"])
                valid_words = c_words.intersection(model_vocab)
                n_words = len(valid_words)
            else:
                n_words = np.nan
                
            data_list.append({
                "Year": year,
                "Cluster": cluster,
                "H1": h1,
                "n_words": n_words,
                "log_n_words": np.log(n_words) if n_words > 0 else np.nan
            })
            
    return pd.DataFrame(data_list).dropna()

def plot_deconfounded(df: pd.DataFrame, output_dir: Path):
    """Perform regression and plot residuals."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Regression: H1 ~ log(n_words)
    slope, intercept, r_value, p_value, std_err = stats.linregress(df["log_n_words"], df["H1"])
    logger.info(f"Regression Result: H1 = {intercept:.4f} + {slope:.4f} * log(n_words)")
    logger.info(f"R-squared: {r_value**2:.4f}, p-value: {p_value:.4e}")
    
    # Calculate Deconfounded H1 (Residuals)
    # We add the global mean H1 to the residual to keep the scale intuitive (centered around mean instead of 0)
    # Or just use raw residuals centered at 0. Let's use 0 for clarity of "excess".
    df["H1_Predicted"] = intercept + slope * df["log_n_words"]
    df["H1_Deconfounded"] = df["H1"] - df["H1_Predicted"]
    
    # 2. Plot Regression Fit
    plt.figure(figsize=(10, 6))
    sns.regplot(data=df, x="log_n_words", y="H1", scatter_kws={'alpha':0.3}, line_kws={'color':'red'})
    plt.title(f"H1 vs. Vocabulary Size (R²={r_value**2:.2f})\nSize accounts for {r_value**2*100:.1f}% of variance")
    plt.xlabel("log(Vocabulary Size)")
    plt.ylabel("H1 Complexity")
    plt.tight_layout()
    plt.savefig(output_dir / "h1_size_regression.png", dpi=150)
    
    # 3. Plot Deconfounded Heatmap
    heatmap_data = df.pivot(index="Cluster", columns="Year", values="H1_Deconfounded")
    
    # Sort by mean deconfounded H1
    mean_deconf = heatmap_data.mean(axis=1).sort_values(ascending=False)
    heatmap_data = heatmap_data.loc[mean_deconf.index]
    
    plt.figure(figsize=(16, 10))
    sns.heatmap(heatmap_data, cmap="RdBu_r", center=0, cbar_kws={'label': 'Deconfounded H1 (Excess Loopiness)'})
    plt.title("Deconfounded Topological Complexity\n(Residuals after removing vocabulary size effect)")
    
    # Add events
    events = {1996: "Web", 2007: "iPhone", 2023: "LLM"}
    years = df["Year"].unique()
    for year, label in events.items():
        if year in years:
            x_loc = list(years).index(year) + 0.5
            plt.axvline(x=x_loc, color='black', linestyle='--', linewidth=1.5)
            plt.text(x_loc, 0, label, rotation=90, verticalalignment='bottom', color='black', fontweight='bold')
            
    plt.tight_layout()
    plt.savefig(output_dir / "h1_deconfounded_heatmap.png", dpi=150)
    
    # 4. Plot Deconfounded Trends (Top/Bottom)
    plt.figure(figsize=(14, 8))
    
    top_clusters = mean_deconf.head(3).index.tolist()
    bottom_clusters = mean_deconf.tail(3).index.tolist()
    
    colors = plt.cm.tab10(np.linspace(0, 1, 6))
    
    for i, cluster in enumerate(top_clusters + bottom_clusters):
        cluster_data = df[df["Cluster"] == cluster]
        plt.plot(cluster_data["Year"], cluster_data["H1_Deconfounded"], marker='o', label=cluster, color=colors[i])
        
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.title("Deconfounded H1 Trends: True Structural Drivers")
    plt.ylabel("Excess Loopiness (Residual)")
    plt.xlabel("Year")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "h1_deconfounded_lines.png", dpi=150)
    
    # Print summary of top/bottom
    print("\nTop 5 'Structurally Complex' Clusters (Size-Adjusted):")
    print(mean_deconf.head(5))
    print("\nBottom 5 'Structurally Simple' Clusters (Size-Adjusted):")
    print(mean_deconf.tail(5))

if __name__ == "__main__":
    results_dir = Path("results/bootstrap_fast")
    clusters_path = Path("results/topology/topic_clusters_data_driven.json")
    models_dir = Path("models/slices")
    output_dir = Path("results/figures/deconfounded")
    years = list(range(1991, 2025))
    
    print("Gathering data (this checks actual model vocabularies)...")
    df = gather_data(results_dir, clusters_path, models_dir, years)
    
    if not df.empty:
        print(f"Data gathered: {len(df)} points. Running regression...")
        plot_deconfounded(df, output_dir)
    else:
        print("No data found!")
