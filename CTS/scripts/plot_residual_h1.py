"""
Visualize H1 Complexity Residuals (Demeaned Analysis).

This script removes the "global growth" component by subtracting the
yearly median H1 from each cluster's H1. This reveals which clusters
are relatively more complex or simple compared to the field average.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
import pandas as pd

def load_data(results_dir: Path, years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load H1 data and calculate residuals."""
    data_list = []
    
    for year in years:
        results_file = results_dir / f"bootstrap_stability_{year}.json"
        if not results_file.exists():
            continue
            
        with open(results_file, "r", encoding="utf-8") as f:
            year_data = json.load(f)
            
        # 1. Extract raw H1 values for this year
        year_h1_values = []
        cluster_names = []
        for cluster, info in year_data.items():
            h1 = info["h1_complexity"]["mean"]
            year_h1_values.append(h1)
            cluster_names.append(cluster)
            
        # 2. Calculate global median for this year
        global_median = np.median(year_h1_values)
        
        # 3. Store data
        for cluster, h1 in zip(cluster_names, year_h1_values):
            data_list.append({
                "Year": year,
                "Cluster": cluster,
                "H1_Raw": h1,
                "Global_Median": global_median,
                "H1_Residual": h1 - global_median
            })
            
    df = pd.DataFrame(data_list)
    return df

def plot_residuals(df: pd.DataFrame, output_dir: Path):
    """Generate heatmap and line plots for residuals."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Pivot for heatmap
    heatmap_data = df.pivot(index="Cluster", columns="Year", values="H1_Residual")
    
    # Sort clusters by mean residual (overall "relative" complexity)
    mean_residuals = heatmap_data.mean(axis=1).sort_values(ascending=False)
    heatmap_data = heatmap_data.loc[mean_residuals.index]
    
    # Plot 1: Heatmap
    plt.figure(figsize=(16, 10))
    sns.heatmap(heatmap_data, cmap="RdBu_r", center=0, annot=False, cbar_kws={'label': 'H1 Residual (Raw - Annual Median)'})
    plt.title("Relative Topological Complexity (Residuals) by Cluster (1991-2024)")
    
    # Add vertical lines for events
    events = {1996: "Web", 2007: "iPhone", 2023: "LLM"}
    years = df["Year"].unique()
    for year, label in events.items():
        if year in years:
            # Find index location for x-axis
            x_loc = list(years).index(year) + 0.5
            plt.axvline(x=x_loc, color='black', linestyle='--', linewidth=1.5)
            plt.text(x_loc, 0, label, rotation=90, verticalalignment='bottom', color='black', fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / "h1_residual_heatmap.png", dpi=150)
    print(f"Saved heatmap to {output_dir / 'h1_residual_heatmap.png'}")
    
    # Plot 2: Selected Line Plot (Top 3 vs Bottom 3)
    top_clusters = mean_residuals.head(3).index.tolist()
    bottom_clusters = mean_residuals.tail(3).index.tolist()
    
    plt.figure(figsize=(14, 8))
    
    # Plot global median trend
    global_trend = df[["Year", "Global_Median"]].drop_duplicates().sort_values("Year")
    plt.plot(global_trend["Year"], global_trend["Global_Median"], 'k--', linewidth=2, label="Global Median (Baseline)", alpha=0.5)
    
    # Plot residuals for selected clusters
    colors = plt.cm.tab10(np.linspace(0, 1, 6))
    
    for i, cluster in enumerate(top_clusters + bottom_clusters):
        cluster_data = df[df["Cluster"] == cluster]
        plt.plot(cluster_data["Year"], cluster_data["H1_Residual"], marker='o', label=f"{cluster} (Res)", color=colors[i])
        
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.title("H1 Residual Trends: Identifying Structural Drivers")
    plt.ylabel("H1 Residual (Relative Complexity)")
    plt.xlabel("Year")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "h1_residual_lines.png", dpi=150)
    print(f"Saved line plot to {output_dir / 'h1_residual_lines.png'}")

if __name__ == "__main__":
    results_dir = Path("results/bootstrap_fast")
    output_dir = Path("results/figures/residuals")
    years = list(range(1991, 2025))
    
    print("Loading data...")
    df = load_data(results_dir, years)
    
    if not df.empty:
        print("Plotting...")
        plot_residuals(df, output_dir)
    else:
        print("No data found!")
