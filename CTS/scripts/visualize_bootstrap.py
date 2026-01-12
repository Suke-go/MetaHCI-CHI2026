"""Visualize bootstrap stability analysis results."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Configure for better aesthetics
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'legend.fontsize': 9,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
})

def load_bootstrap_results(results_dir: Path) -> dict:
    """Load all bootstrap stability results."""
    results = {}
    for f in sorted(results_dir.glob("bootstrap_stability_*.json")):
        if f.stat().st_size > 5000:  # Skip incomplete files
            year = int(f.stem.split("_")[-1])
            with open(f, encoding="utf-8") as fp:
                results[year] = json.load(fp)
    return results

def plot_h1_complexity_trends(results: dict, output_path: Path):
    """Create H1_Complexity time series plot."""
    years = sorted(results.keys())
    topics = ["ai_ml", "health", "privacy", "mobile", "learning", "gaming", "social", "accessibility"]
    
    # Topic display names and colors
    topic_config = {
        "ai_ml": {"name": "AI/ML", "color": "#E63946", "marker": "o"},
        "health": {"name": "Health", "color": "#2A9D8F", "marker": "s"},
        "privacy": {"name": "Privacy", "color": "#E9C46A", "marker": "^"},
        "mobile": {"name": "Mobile", "color": "#264653", "marker": "D"},
        "learning": {"name": "Learning", "color": "#F4A261", "marker": "v"},
        "gaming": {"name": "Gaming", "color": "#9B59B6", "marker": "p"},
        "social": {"name": "Social", "color": "#3498DB", "marker": "h"},
        "accessibility": {"name": "Accessibility", "color": "#1ABC9C", "marker": "*"},
    }
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    for topic in topics:
        cfg = topic_config[topic]
        h1_values = [results[y][topic]["h1_complexity"]["mean"] for y in years]
        ci_low = [results[y][topic]["h1_complexity"]["ci_low"] for y in years]
        ci_high = [results[y][topic]["h1_complexity"]["ci_high"] for y in years]
        
        # Plot line with confidence interval
        ax.fill_between(years, ci_low, ci_high, alpha=0.15, color=cfg["color"])
        ax.plot(years, h1_values, label=cfg["name"], color=cfg["color"], 
                marker=cfg["marker"], markersize=5, linewidth=1.5, alpha=0.9)
    
    # Annotations for key events
    ax.axvline(x=2007, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.text(2007.2, 0.082, 'iPhone', fontsize=9, color='gray', rotation=90, va='bottom')
    
    ax.axvline(x=2020, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.text(2020.2, 0.082, 'COVID-19', fontsize=9, color='gray', rotation=90, va='bottom')
    
    ax.axvline(x=2022, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.text(2022.2, 0.082, 'ChatGPT', fontsize=9, color='gray', rotation=90, va='bottom')
    
    ax.set_xlabel("Year")
    ax.set_ylabel("H1_Complexity (Topological Complexity)")
    ax.set_title("Evolution of Semantic Space Complexity in HCI Research (1999-2024)\nBootstrap Analysis with 95% Confidence Intervals", fontsize=13)
    ax.legend(loc='upper right', ncol=2, framealpha=0.9)
    ax.set_xlim(1998, 2025)
    ax.set_ylim(0.035, 0.090)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

def plot_selected_topics(results: dict, output_path: Path):
    """Create focused plot for key topics."""
    years = sorted(results.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    topics_to_plot = [
        ("ai_ml", "AI/ML - Persistent Complexity", "#E63946"),
        ("health", "Health - Declining Complexity", "#2A9D8F"),
        ("privacy", "Privacy - Event-Driven Changes", "#E9C46A"),
        ("mobile", "Mobile - Maturation Pattern", "#264653"),
    ]
    
    for ax, (topic, title, color) in zip(axes.flat, topics_to_plot):
        h1_values = [results[y][topic]["h1_complexity"]["mean"] for y in years]
        ci_low = [results[y][topic]["h1_complexity"]["ci_low"] for y in years]
        ci_high = [results[y][topic]["h1_complexity"]["ci_high"] for y in years]
        
        ax.fill_between(years, ci_low, ci_high, alpha=0.3, color=color)
        ax.plot(years, h1_values, color=color, linewidth=2, marker='o', markersize=4)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel("Year")
        ax.set_ylabel("H1_Complexity")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(1998, 2025)
        
        # Trend line
        import numpy as np
        z = np.polyfit(years, h1_values, 1)
        p = np.poly1d(z)
        ax.plot(years, p(years), "--", color=color, alpha=0.5, linewidth=1)
        
        # Show trend direction
        trend = "↓" if z[0] < 0 else "↑"
        ax.text(0.95, 0.95, f"Trend: {trend} ({z[0]*1000:.2f}/yr)", 
                transform=ax.transAxes, ha='right', va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.suptitle("Topological Complexity Patterns in HCI Research Topics", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    results_dir = Path("results/bootstrap")
    output_dir = Path("results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading bootstrap results...")
    results = load_bootstrap_results(results_dir)
    print(f"Loaded {len(results)} years of data")
    
    print("Creating visualizations...")
    plot_h1_complexity_trends(results, output_dir / "h1_complexity_trends.png")
    plot_selected_topics(results, output_dir / "h1_complexity_topics.png")
    
    print("Done!")
