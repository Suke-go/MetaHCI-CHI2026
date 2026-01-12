"""
Poster Figure Generator for CHI Submission
-------------------------------------------
Generates publication-quality figures for the HCI Trend Analysis poster:
1. W(t) Time Series: Structural change over 25 years
2. Concept Network Graph: 2024 stable connections
3. Δsupport Bar Chart: New vs Lost connections
4. Null Distribution: Statistical validation
"""

import json
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from pathlib import Path
from collections import defaultdict

# Japanese font setup
plt.rcParams['font.family'] = ['MS Gothic', 'Hiragino Sans', 'Yu Gothic', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# Output directory
OUTPUT_DIR = Path("results/poster_figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_phase_transition_data():
    """Load phase transition analysis results."""
    report_path = Path("results/atlas_reports/phase_transition_report.json")
    if not report_path.exists():
        print(f"Report not found: {report_path}")
        return None
    
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_checkpoint_data():
    """Load checkpoint data with all edge supports."""
    checkpoint_path = Path("results/atlas_reports/phase_transition_checkpoint.json")
    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        return None
    
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        return json.load(f)


def fig1_time_series_w(data: dict, save_path: Path):
    """
    Figure 1: W(t) Time Series (構造変化量の時系列)
    
    Shows how much the conceptual structure changed each year.
    Highlights major events (iPhone, Facebook, Oculus, COVID, ChatGPT).
    """
    metrics = data.get("metrics", [])
    if not metrics:
        print("No metrics found in data")
        return
    
    years = [m["year"] for m in metrics]
    w_values = [m["W"] for m in metrics]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Main line plot
    ax.plot(years, w_values, 'o-', color='#2196F3', linewidth=2.5, markersize=8, label='W(t)')
    ax.fill_between(years, w_values, alpha=0.2, color='#2196F3')
    
    # Average line
    avg_w = np.mean(w_values)
    ax.axhline(y=avg_w, color='gray', linestyle='--', linewidth=1.5, label=f'平均 ({avg_w:.1f})')
    
    # Highlight major transition years with annotations
    events = {
        2012: ("Social Turn\n(SNS普及)", 24.2),
        2016: ("VR Turn\n(HMD普及)", 25.1),
        2020: ("Remote Turn\n(COVID-19)", 24.7),
        2024: ("GenAI Turn\n(ChatGPT)", 23.4),
    }
    
    for year, (label, w) in events.items():
        if year in years:
            idx = years.index(year)
            ax.annotate(
                label,
                xy=(year, w_values[idx]),
                xytext=(year, w_values[idx] + 3),
                fontsize=10,
                ha='center',
                arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7)
            )
    
    ax.set_xlabel('年', fontsize=14)
    ax.set_ylabel('構造変化量 W(t)', fontsize=14)
    ax.set_title('HCI研究の構造変化量（2011-2024）', fontsize=16, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(min(years) - 0.5, max(years) + 0.5)
    ax.set_ylim(0, max(w_values) + 8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def fig2_delta_support_bar(data: dict, save_path: Path):
    """
    Figure 2: Δsupport Bar Chart (安定度変化の棒グラフ)
    
    Shows which concept pairs gained or lost stability between baseline and 2024.
    """
    # Get 2024 metrics from the data
    metrics = data.get("metrics", [])
    if not metrics:
        return
    
    # Find 2024's top drivers
    m_2024 = next((m for m in metrics if m["year"] == 2024), None)
    if not m_2024:
        return
    
    drivers = m_2024.get("top_drivers", [])
    
    # Also gather from target_audit
    audit = data.get("target_audit", {})
    audit_drivers = audit.get("top_drivers", [])
    
    # Combine and dedupe
    all_drivers = drivers + audit_drivers
    seen = set()
    unique_drivers = []
    for d in all_drivers:
        if d["edge"] not in seen:
            unique_drivers.append(d)
            seen.add(d["edge"])
    
    # Sort by absolute delta
    unique_drivers.sort(key=lambda x: abs(x["delta"]), reverse=True)
    top_n = unique_drivers[:15]
    
    edges = [d["edge"].replace("--", " − ") for d in top_n]
    deltas = [d["delta"] for d in top_n]
    
    # Colors: green for positive, red for negative
    colors = ['#4CAF50' if d > 0 else '#F44336' for d in deltas]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    y_pos = np.arange(len(edges))
    bars = ax.barh(y_pos, deltas, color=colors, edgecolor='white', height=0.7)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(edges, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel('安定度の変化 (Δsupport)', fontsize=13)
    ax.set_title('概念ペアの安定度変化（2024年 vs 過去）', fontsize=15, fontweight='bold')
    ax.axvline(x=0, color='black', linewidth=1)
    ax.grid(True, axis='x', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, deltas):
        x_pos = bar.get_width()
        ha = 'left' if x_pos >= 0 else 'right'
        offset = 0.02 if x_pos >= 0 else -0.02
        ax.text(x_pos + offset, bar.get_y() + bar.get_height()/2,
                f'{val:+.2f}', va='center', ha=ha, fontsize=10, fontweight='bold')
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#4CAF50', label='新たに強まった結びつき'),
        Patch(facecolor='#F44336', label='弱まった/消えた結びつき')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def fig3_concept_network(checkpoint: dict, save_path: Path):
    """
    Figure 3: 2024 Concept Network (概念ネットワーク)
    
    Visualizes the stable connections in 2024 as a network graph.
    """
    try:
        import networkx as nx
    except ImportError:
        print("NetworkX not installed, skipping network figure")
        return
    
    supports_2024 = checkpoint.get("2024", {})
    if not supports_2024:
        print("No 2024 data in checkpoint")
        return
    
    # Filter to stable edges (support >= 0.20)
    stable_edges = [(e.split("--"), s) for e, s in supports_2024.items() if s >= 0.20]
    
    if not stable_edges:
        print("No stable edges found")
        return
    
    G = nx.Graph()
    for (u, v), support in stable_edges:
        G.add_edge(u, v, weight=support)
    
    # Node sizes based on degree
    degrees = dict(G.degree())
    node_sizes = [300 + degrees[n] * 150 for n in G.nodes()]
    
    # Edge widths based on support
    edge_widths = [G[u][v]['weight'] * 5 for u, v in G.edges()]
    
    # Layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.6, edge_color='#2196F3', ax=ax)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='#FF9800', 
                           edgecolors='white', linewidths=2, ax=ax)
    
    # Draw labels
    nx.draw_networkx_labels(G, pos, font_size=10, font_family='sans-serif', ax=ax)
    
    ax.set_title('2024年 HCI概念ネットワーク（安定度 ≥ 0.20）', fontsize=16, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def fig4_null_distribution(save_path: Path):
    """
    Figure 4: Null Distribution vs Observed (統計検定の視覚化)
    
    Shows the null distribution and observed value for grounding test.
    """
    # These values are from the S5 test results
    observed = 13
    null_mean = 9.74
    null_std = 1.55
    
    # Generate null distribution
    x = np.linspace(null_mean - 4*null_std, null_mean + 4*null_std, 100)
    y = (1 / (null_std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - null_mean) / null_std) ** 2)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Null distribution
    ax.fill_between(x, y, alpha=0.3, color='#2196F3', label='Null分布')
    ax.plot(x, y, color='#2196F3', linewidth=2)
    
    # Observed value
    ax.axvline(x=observed, color='#F44336', linewidth=3, linestyle='-', label=f'観測値 ({observed})')
    
    # p-value region
    x_fill = x[x >= observed]
    y_fill = (1 / (null_std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_fill - null_mean) / null_std) ** 2)
    ax.fill_between(x_fill, y_fill, alpha=0.5, color='#F44336', label='p値領域')
    
    # Annotations
    z_score = (observed - null_mean) / null_std
    ax.annotate(
        f'Z = {z_score:.2f}\np = 0.02',
        xy=(observed, 0.15),
        xytext=(observed + 1.5, 0.2),
        fontsize=12,
        ha='left',
        arrowprops=dict(arrowstyle='->', color='black'),
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black')
    )
    
    ax.set_xlabel('安定ペア数', fontsize=13)
    ax.set_ylabel('確率密度', fontsize=13)
    ax.set_title('統計的検証：偶然 vs 観測値', fontsize=15, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def fig5_jaccard_dissimilarity(data: dict, save_path: Path):
    """
    Figure 5: Jaccard Dissimilarity D(t) Time Series
    
    Shows structural dissimilarity (how different each year's network is from the previous).
    """
    metrics = data.get("metrics", [])
    if not metrics:
        return
    
    years = [m["year"] for m in metrics]
    d_values = [m["D"] for m in metrics]
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    ax.bar(years, d_values, color='#9C27B0', edgecolor='white', alpha=0.8)
    
    ax.set_xlabel('年', fontsize=13)
    ax.set_ylabel('Jaccard乖離度 D(t)', fontsize=13)
    ax.set_title('年間の構造乖離度（概念ネットワークの入れ替わり）', fontsize=15, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=1, label='完全入替 (D=1.0)')
    ax.legend(fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    print("="*60)
    print("POSTER FIGURE GENERATOR")
    print("="*60)
    
    # Load data
    print("\n[1] Loading data...")
    data = load_phase_transition_data()
    checkpoint = load_checkpoint_data()
    
    if data is None:
        print("ERROR: Phase transition data not found. Run analyze_phase_transitions.py first.")
        return
    
    # Generate figures
    print("\n[2] Generating figures...")
    
    # Figure 1: W(t) Time Series
    fig1_time_series_w(data, OUTPUT_DIR / "fig1_w_timeseries.png")
    
    # Figure 2: Δsupport Bar Chart
    fig2_delta_support_bar(data, OUTPUT_DIR / "fig2_delta_support.png")
    
    # Figure 3: Concept Network
    if checkpoint:
        fig3_concept_network(checkpoint, OUTPUT_DIR / "fig3_concept_network.png")
    
    # Figure 4: Null Distribution
    fig4_null_distribution(OUTPUT_DIR / "fig4_null_distribution.png")
    
    # Figure 5: Jaccard Dissimilarity
    fig5_jaccard_dissimilarity(data, OUTPUT_DIR / "fig5_jaccard_d.png")
    
    print("\n[3] Done!")
    print(f"Figures saved to: {OUTPUT_DIR.absolute()}")
    print("="*60)


if __name__ == "__main__":
    main()
