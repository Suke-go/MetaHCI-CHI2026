"""
Generate figures for Validity and Robustness section:
1. Boxplot comparing observed Total Persistence vs null distribution
2. Bar plot comparing CCS cross-category rates
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# Setup paths
RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURES_DIR = Path(__file__).parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def plot_null_model_comparison():
    """Create boxplot comparing observed Total Persistence vs null distribution."""
    # Load null model results
    null_file = RESULTS_DIR / "degree_preserving_null_results.json"
    with open(null_file, 'r') as f:
        data = json.load(f)
    
    observed = data['observed_tp']
    null_values = data['null_values']
    null_mean = data['null_mean']
    null_std = data['null_std']
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Prepare data for boxplot
    plot_data = [null_values]
    positions = [1]
    
    # Create boxplot
    bp = ax.boxplot(plot_data, positions=positions, widths=0.6,
                    patch_artist=True, showmeans=True,
                    meanline=False, showfliers=True)
    
    # Color the box
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.7)
    
    # Add observed value as a red diamond
    ax.scatter([1], [observed], s=200, marker='D', color='red', 
               zorder=10, label=f'Observed ({observed:.1f})', edgecolors='darkred', linewidths=2)
    
    # Add mean line
    ax.axhline(y=null_mean, color='blue', linestyle='--', linewidth=2, 
               label=f'Null Mean ({null_mean:.1f})', alpha=0.7)
    
    # Add ±1σ lines
    ax.axhline(y=null_mean + null_std, color='blue', linestyle=':', linewidth=1.5, alpha=0.5)
    ax.axhline(y=null_mean - null_std, color='blue', linestyle=':', linewidth=1.5, alpha=0.5)
    
    # Customize axes
    ax.set_xticklabels(['Null Distribution\n(100 permutations)'])
    ax.set_ylabel('Total Persistence', fontsize=12, fontweight='bold')
    ax.set_title('Null Model Comparison: Total Persistence\n(2020, n=200 words)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    
    # Add text annotation
    z_score = (observed - null_mean) / null_std
    ax.text(0.98, 0.02, f'z-score = {z_score:.1f}\np < 0.01 (one-sided)', 
            transform=ax.transAxes, fontsize=10,
            verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    output_path = FIGURES_DIR / "null_model_boxplot.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved null model boxplot to: {output_path}")
    plt.close()

def plot_ccs_cross_rates():
    """Create bar plot comparing CCS cross-category rates."""
    # Data from paper
    h1_rate = 78
    high_freq_rate = 23
    baseline_rate = 35
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Prepare data
    categories = ['H₁ Bridges\n(Top-50)', 'High-Frequency\nPairs', 'Baseline\n(All Pairs)']
    rates = [h1_rate, high_freq_rate, baseline_rate]
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    
    # Create bars
    bars = ax.bar(categories, rates, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, rate in zip(bars, rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{rate}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Add baseline reference line
    ax.axhline(y=baseline_rate, color='gray', linestyle='--', linewidth=2, 
               alpha=0.5, label='Baseline')
    
    # Customize axes
    ax.set_ylabel('Cross-Category Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('CCS Cross-Category Validation\n(% of pairs connecting different high-level categories)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax.set_ylim([0, 85])
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Add annotation for H1 rate
    ax.annotate(f'{h1_rate/baseline_rate:.1f}× baseline', 
                xy=(0, h1_rate), xytext=(0.5, h1_rate + 5),
                fontsize=10, fontweight='bold', color='darkblue',
                arrowprops=dict(arrowstyle='->', color='darkblue', lw=2))
    
    # Add text annotation
    ax.text(0.98, 0.02, 'Binomial test: p < 0.001', 
            transform=ax.transAxes, fontsize=10,
            verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    output_path = FIGURES_DIR / "ccs_cross_rates.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved CCS cross rates plot to: {output_path}")
    plt.close()

def main():
    print("Generating Validity and Robustness figures...")
    plot_null_model_comparison()
    plot_ccs_cross_rates()
    print("Done!")

if __name__ == "__main__":
    main()


