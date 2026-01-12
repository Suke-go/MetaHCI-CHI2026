"""
Visualize Representative Cycle Comparison (The 'Robust Killer Figure').

This script plots the empirically grounded 1996 and 2024 cycles for Cluster 1 (AI),
annotating them with stability scores and supporting papers.
"""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from pathlib import Path

def plot_cycles(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Data from extract_robust_evidence.py
    cycle_1996 = [
        "strategically", "managed", "tied", "aligned", "closely"
    ]
    
    cycle_2024 = [
        "male", "rated", "responded", "interacted", "exposed", 
        "prompted", "attempted", "looked", "examined", "reviewed", "randomly"
    ]
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # 1. Plot 1996 Cycle
    G1 = nx.cycle_graph(len(cycle_1996))
    pos1 = nx.circular_layout(G1)
    
    nx.draw_networkx_nodes(G1, pos1, ax=axes[0], node_color='#A0CBE8', node_size=3000, alpha=0.9, edgecolors='black')
    nx.draw_networkx_edges(G1, pos1, ax=axes[0], width=2, alpha=0.6, edge_color='gray')
    
    labels1 = {i: w for i, w in enumerate(cycle_1996)}
    nx.draw_networkx_labels(G1, pos1, labels1, ax=axes[0], font_size=11, font_weight='bold')
    
    axes[0].set_title("1996 AI Cycle: The 'Management' Loop", fontsize=16, fontweight='bold')
    axes[0].text(0, 0, "Strategic\nProcess", ha='center', va='center', fontsize=14, color='gray', style='italic')
    
    # Add Evidence Block
    evidence_text_1996 = (
        "Stability: 0.30\n"
        "Key Context: Project Management\n"
        "(Process alignment)"
    )
    axes[0].text(0, -1.3, evidence_text_1996, ha='center', va='top', fontsize=10, 
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
    axes[0].axis('off')
    
    # 2. Plot 2024 Cycle
    G2 = nx.cycle_graph(len(cycle_2024))
    pos2 = nx.circular_layout(G2)
    
    # Highlight Identity nodes
    identity_nodes = ["male", "rated", "interacted"]
    node_colors = ['#FF9D9A' if w in identity_nodes else '#F2F2F2' for w in cycle_2024]
    
    nx.draw_networkx_nodes(G2, pos2, ax=axes[1], node_color=node_colors, node_size=3000, alpha=0.9, edgecolors='black')
    nx.draw_networkx_edges(G2, pos2, ax=axes[1], width=2, alpha=0.6, edge_color='gray')
    
    labels2 = {i: w for i, w in enumerate(cycle_2024)}
    nx.draw_networkx_labels(G2, pos2, labels2, ax=axes[1], font_size=11, font_weight='bold')
    
    axes[1].set_title("2024 AI Cycle: The 'Subject' Loop", fontsize=16, fontweight='bold')
    axes[1].text(0, 0, "Identity &\nInteraction", ha='center', va='center', fontsize=14, color='gray', style='italic')
    
    # Add Evidence Block (Supporting Papers)
    evidence_text_2024 = (
        "Stability: 0.35 (Modest but structural)\n"
        "Supporting Papers (>2 words):\n"
        "• 'The Sound of Support...' (2024)\n"
        "• 'Backseat Gaming...' (2024)\n"
        "• 'Colonial Impulse of NLP...' (2024)"
    )
    axes[1].text(0, -1.3, evidence_text_2024, ha='center', va='top', fontsize=10, 
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
    axes[1].axis('off')
    
    plt.suptitle("Evidence of Semantic Re-wiring in AI (Cluster 1) ", fontsize=18, y=0.98)
    plt.tight_layout()
    plt.savefig(output_dir / "cycle_comparison_robust.png", dpi=150)
    print(f"Saved robust cycle plot to {output_dir / 'cycle_comparison_robust.png'}")

if __name__ == "__main__":
    output_dir = Path("results/figures/cycles")
    plot_cycles(output_dir)
