"""Visualize H1 Complexity trends across years for data-driven clusters."""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load results
results_dir = Path("results/bootstrap_fast")
years = list(range(1991, 2025))

# Define key events for annotation
events = {
    1996: "Web Era",
    2007: "iPhone",
    2023: "LLM Era"
}

# Collect data
cluster_data = {}

for year in years:
    results_file = results_dir / f"bootstrap_stability_{year}.json"
    if not results_file.exists():
        print(f"Missing: {results_file}")
        continue
    
    with open(results_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    for cluster_name, cluster_info in data.items():
        if cluster_name not in cluster_data:
            cluster_data[cluster_name] = {"years": [], "h1_mean": [], "h1_ci_low": [], "h1_ci_high": []}
        
        h1 = cluster_info["h1_complexity"]
        cluster_data[cluster_name]["years"].append(year)
        cluster_data[cluster_name]["h1_mean"].append(h1["mean"])
        cluster_data[cluster_name]["h1_ci_low"].append(h1["ci_low"])
        cluster_data[cluster_name]["h1_ci_high"].append(h1["ci_high"])

# Sort clusters by mean H1 in 2024 for interesting ordering
cluster_means_2024 = {}
for name, data in cluster_data.items():
    if 2024 in data["years"]:
        idx = data["years"].index(2024)
        cluster_means_2024[name] = data["h1_mean"][idx]

sorted_clusters = sorted(cluster_means_2024.keys(), key=lambda x: cluster_means_2024[x], reverse=True)

# Create plot
fig, ax = plt.subplots(figsize=(14, 8))

# Use a colormap
colors = plt.cm.tab20(np.linspace(0, 1, len(sorted_clusters)))

for i, cluster_name in enumerate(sorted_clusters):
    data = cluster_data[cluster_name]
    years_arr = np.array(data["years"])
    h1_mean = np.array(data["h1_mean"])
    h1_ci_low = np.array(data["h1_ci_low"])
    h1_ci_high = np.array(data["h1_ci_high"])
    
    ax.plot(years_arr, h1_mean, 'o-', color=colors[i], label=cluster_name, linewidth=1.5, markersize=6)
    ax.fill_between(years_arr, h1_ci_low, h1_ci_high, alpha=0.15, color=colors[i])

# Plot events
for year, label in events.items():
    ax.axvline(x=year, color='red', linestyle='--', alpha=0.5)
    ax.text(year, ax.get_ylim()[1], label, rotation=90, verticalalignment='top', color='red')

ax.set_xlabel("Year", fontsize=12)
ax.set_ylabel("H1 Complexity (L2 norm)", fontsize=12)
ax.set_title("H1 Complexity Evolution: Data-Driven Clusters (Language Network Analysis)", fontsize=14)
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8, ncol=1)
ax.grid(True, alpha=0.3)
ax.set_xticks(years)

plt.tight_layout()
plt.savefig("results/figures/h1_complexity_data_driven.png", dpi=150, bbox_inches='tight')
print("Saved: results/figures/h1_complexity_data_driven.png")

# Summary table
print("\n" + "="*60)
print("H1 COMPLEXITY SUMMARY (Data-Driven Clusters)")
print("="*60)
print(f"{'Cluster':<15} | {'2010':>8} | {'2015':>8} | {'2020':>8} | {'2024':>8} | {'Trend':>8}")
print("-"*60)

for cluster_name in sorted_clusters[:10]:  # Top 10
    data = cluster_data[cluster_name]
    row = [cluster_name]
    
    for year in [2010, 2015, 2020, 2024]:
        if year in data["years"]:
            idx = data["years"].index(year)
            row.append(f"{data['h1_mean'][idx]:.4f}")
        else:
            row.append("N/A")
    
    # Calculate trend
    if 2010 in data["years"] and 2024 in data["years"]:
        idx_2010 = data["years"].index(2010)
        idx_2024 = data["years"].index(2024)
        trend = data["h1_mean"][idx_2024] - data["h1_mean"][idx_2010]
        trend_str = f"+{trend:.4f}" if trend > 0 else f"{trend:.4f}"
    else:
        trend_str = "N/A"
    
    print(f"{row[0]:<15} | {row[1]:>8} | {row[2]:>8} | {row[3]:>8} | {row[4]:>8} | {trend_str:>8}")

# plt.show()
