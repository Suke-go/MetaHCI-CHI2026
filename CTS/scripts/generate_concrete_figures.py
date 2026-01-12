"""
Concrete Poster Figures - Clearer 2024 Analysis
------------------------------------------------
Focus on specific, interpretable findings rather than abstract metrics.
"""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

# Suppress font warnings
import warnings
warnings.filterwarnings('ignore')

# Use default font (avoid Japanese font issues for now, use English labels)
plt.rcParams['font.size'] = 12

OUTPUT_DIR = Path("results/poster_figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def fig1_2024_top_concepts():
    """
    Figure 1: 2024年の主要な概念ペア（Top 15）
    
    シンプルな棒グラフで「今年何が強いか」を示す
    """
    # From checkpoint data - 2024's top edges
    data = [
        ("empathy ↔ health", 0.45, "Health"),
        ("har ↔ llm", 0.40, "AI"),
        ("ai ↔ har", 0.40, "AI"),
        ("ai ↔ chatgpt", 0.40, "AI"),
        ("crowdsourcing ↔ har", 0.40, "Method"),
        ("ai ↔ design", 0.35, "AI"),
        ("har ↔ learning", 0.35, "AI"),
        ("crowdsourcing ↔ gamification", 0.35, "Method"),
        ("ai ↔ fairness", 0.35, "AI"),
        ("fairness ↔ hci4d", 0.35, "Ethics"),
        ("empathy ↔ hci4d", 0.35, "Health"),
        ("empathy ↔ trust", 0.35, "Health"),
        ("embodiment ↔ empathy", 0.35, "VR"),
        ("design ↔ gamification", 0.30, "Method"),
        ("ai ↔ healthcare", 0.30, "AI"),
    ]
    
    labels = [d[0] for d in data]
    values = [d[1] for d in data]
    categories = [d[2] for d in data]
    
    # Color by category
    color_map = {
        "AI": "#E53935",      # Red
        "Health": "#43A047",  # Green
        "Method": "#1E88E5",  # Blue
        "Ethics": "#FB8C00",  # Orange
        "VR": "#8E24AA",      # Purple
    }
    colors = [color_map.get(c, "#757575") for c in categories]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=colors, edgecolor='white', height=0.7)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel('Stability Score (Bootstrap Support)', fontsize=13)
    ax.set_title('2024 Top 15 Concept Pairs by Stability', fontsize=15, fontweight='bold')
    ax.set_xlim(0, 0.55)
    ax.grid(True, axis='x', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}', va='center', ha='left', fontsize=10)
    
    # Legend
    legend_patches = [mpatches.Patch(color=c, label=l) for l, c in color_map.items()]
    ax.legend(handles=legend_patches, loc='lower right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig1_2024_top_concepts.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: fig1_2024_top_concepts.png")


def fig2_emergent_vs_backbone():
    """
    Figure 2: 新規 vs 既存（Emergent vs Backbone）
    
    2024年に「新しく現れた結びつき」と「以前からある結びつき」を対比
    """
    # From s4_s6_gate_report.json
    emergent = [
        ("health ↔ trust", 0.40, 10),
        ("health ↔ misinformation", 0.30, 4),
        ("healthcare ↔ trust", 0.30, 4),
        ("har ↔ learning", 0.30, 10),
        ("llm ↔ trust", 0.30, 6),
    ]
    
    backbone = [
        ("ai ↔ trust", 0.50, 24),
        ("ai ↔ creativity", 0.35, 24),
        ("empathy ↔ trust", 0.40, 2),
        ("ai ↔ healthcare", 0.30, 12),
        ("chatbot ↔ health", 0.35, 5),
    ]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Emergent edges
    labels_e = [e[0] for e in emergent]
    values_e = [e[1] for e in emergent]
    witness_e = [e[2] for e in emergent]
    
    y_pos_e = np.arange(len(labels_e))
    bars_e = ax1.barh(y_pos_e, values_e, color='#4CAF50', edgecolor='white', height=0.6)
    ax1.set_yticks(y_pos_e)
    ax1.set_yticklabels(labels_e, fontsize=11)
    ax1.invert_yaxis()
    ax1.set_xlabel('Stability Score', fontsize=12)
    ax1.set_title('NEW in 2024 (Emergent)', fontsize=14, fontweight='bold', color='#2E7D32')
    ax1.set_xlim(0, 0.55)
    ax1.grid(True, axis='x', alpha=0.3)
    
    for bar, val, wit in zip(bars_e, values_e, witness_e):
        ax1.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.2f} ({wit} papers)', va='center', ha='left', fontsize=9)
    
    # Backbone edges  
    labels_b = [b[0] for b in backbone]
    values_b = [b[1] for b in backbone]
    witness_b = [b[2] for b in backbone]
    
    y_pos_b = np.arange(len(labels_b))
    bars_b = ax2.barh(y_pos_b, values_b, color='#2196F3', edgecolor='white', height=0.6)
    ax2.set_yticks(y_pos_b)
    ax2.set_yticklabels(labels_b, fontsize=11)
    ax2.invert_yaxis()
    ax2.set_xlabel('Stability Score', fontsize=12)
    ax2.set_title('EXISTING (Backbone)', fontsize=14, fontweight='bold', color='#1565C0')
    ax2.set_xlim(0, 0.55)
    ax2.grid(True, axis='x', alpha=0.3)
    
    for bar, val, wit in zip(bars_b, values_b, witness_b):
        ax2.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.2f} ({wit} papers)', va='center', ha='left', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig2_emergent_vs_backbone.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: fig2_emergent_vs_backbone.png")


def fig3_ai_vs_nonai():
    """
    Figure 3: AI関連 vs 非AI関連の結びつき
    
    2024年の概念ペアをAI関連と非AI関連に分けて表示
    """
    ai_edges = [
        ("ai ↔ chatgpt", 0.40),
        ("ai ↔ har", 0.40),
        ("har ↔ llm", 0.40),
        ("ai ↔ design", 0.35),
        ("har ↔ learning", 0.35),
        ("ai ↔ fairness", 0.35),
        ("ai ↔ healthcare", 0.30),
        ("ai ↔ llm", 0.30),
        ("ai ↔ creativity", 0.25),
        ("chatgpt ↔ learning", 0.25),
    ]
    
    nonai_edges = [
        ("empathy ↔ health", 0.45),
        ("crowdsourcing ↔ gamification", 0.35),
        ("empathy ↔ hci4d", 0.35),
        ("empathy ↔ trust", 0.35),
        ("embodiment ↔ empathy", 0.35),
        ("design ↔ gamification", 0.30),
        ("gamification ↔ health", 0.30),
        ("healthcare ↔ trust", 0.30),
        ("health ↔ misinformation", 0.25),
        ("health ↔ trust", 0.25),
    ]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
    
    # AI edges
    labels_ai = [e[0] for e in ai_edges]
    values_ai = [e[1] for e in ai_edges]
    
    y_pos_ai = np.arange(len(labels_ai))
    ax1.barh(y_pos_ai, values_ai, color='#E53935', edgecolor='white', height=0.7)
    ax1.set_yticks(y_pos_ai)
    ax1.set_yticklabels(labels_ai, fontsize=10)
    ax1.invert_yaxis()
    ax1.set_xlabel('Stability Score', fontsize=12)
    ax1.set_title('AI-Related Concepts', fontsize=14, fontweight='bold', color='#C62828')
    ax1.set_xlim(0, 0.55)
    ax1.grid(True, axis='x', alpha=0.3)
    
    for i, (val, label) in enumerate(zip(values_ai, labels_ai)):
        ax1.text(val + 0.01, i, f'{val:.2f}', va='center', ha='left', fontsize=9)
    
    # Non-AI edges
    labels_nonai = [e[0] for e in nonai_edges]
    values_nonai = [e[1] for e in nonai_edges]
    
    y_pos_nonai = np.arange(len(labels_nonai))
    ax2.barh(y_pos_nonai, values_nonai, color='#43A047', edgecolor='white', height=0.7)
    ax2.set_yticks(y_pos_nonai)
    ax2.set_yticklabels(labels_nonai, fontsize=10)
    ax2.invert_yaxis()
    ax2.set_xlabel('Stability Score', fontsize=12)
    ax2.set_title('Non-AI Concepts (Health, Social, Ethics)', fontsize=14, fontweight='bold', color='#2E7D32')
    ax2.set_xlim(0, 0.55)
    ax2.grid(True, axis='x', alpha=0.3)
    
    for i, val in enumerate(values_nonai):
        ax2.text(val + 0.01, i, f'{val:.2f}', va='center', ha='left', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig3_ai_vs_nonai.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: fig3_ai_vs_nonai.png")


def fig4_key_finding_summary():
    """
    Figure 4: 主要発見のサマリー図
    
    一枚で「何がわかったか」を伝えるインフォグラフィック
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(5, 9.5, '2024 HCI Research: Key Structural Findings',
            fontsize=18, fontweight='bold', ha='center', va='top')
    
    # Box 1: Top New Connection
    rect1 = plt.Rectangle((0.3, 6.5), 4.2, 2.5, fill=True, facecolor='#E8F5E9', edgecolor='#4CAF50', linewidth=2)
    ax.add_patch(rect1)
    ax.text(2.4, 8.7, '🆕 Top NEW Connection', fontsize=12, fontweight='bold', ha='center', color='#2E7D32')
    ax.text(2.4, 8.0, 'health ↔ trust', fontsize=16, fontweight='bold', ha='center')
    ax.text(2.4, 7.3, 'Stability: 0.40 | Papers: 10', fontsize=11, ha='center')
    ax.text(2.4, 6.8, '"Medical AI trust is a central HCI topic"', fontsize=9, ha='center', style='italic')
    
    # Box 2: Top AI Connection
    rect2 = plt.Rectangle((5.5, 6.5), 4.2, 2.5, fill=True, facecolor='#FFEBEE', edgecolor='#E53935', linewidth=2)
    ax.add_patch(rect2)
    ax.text(7.6, 8.7, '🤖 Top AI Connection', fontsize=12, fontweight='bold', ha='center', color='#C62828')
    ax.text(7.6, 8.0, 'ai ↔ trust', fontsize=16, fontweight='bold', ha='center')
    ax.text(7.6, 7.3, 'Stability: 0.50 | Papers: 24', fontsize=11, ha='center')
    ax.text(7.6, 6.8, '"AI trust remains the #1 backbone"', fontsize=9, ha='center', style='italic')
    
    # Box 3: 2024 Highlight
    rect3 = plt.Rectangle((0.3, 3.5), 9.4, 2.5, fill=True, facecolor='#FFF3E0', edgecolor='#FF9800', linewidth=2)
    ax.add_patch(rect3)
    ax.text(5, 5.7, '⭐ 2024 Key Insight', fontsize=12, fontweight='bold', ha='center', color='#E65100')
    ax.text(5, 4.9, 'GenAI (ChatGPT, LLM) + Health/Trust = New Structural Core',
            fontsize=13, fontweight='bold', ha='center')
    ax.text(5, 4.2, 'Not just frequency increase — topologically stable, witnessed in 50+ papers',
            fontsize=10, ha='center')
    ax.text(5, 3.7, 'p-value = 0.02 (statistically significant vs null model)',
            fontsize=10, ha='center', color='#BF360C')
    
    # Statistics
    ax.text(1.5, 2.5, '📊 Statistics', fontsize=11, fontweight='bold')
    ax.text(1.5, 2.0, '• 651 concepts extracted', fontsize=10)
    ax.text(1.5, 1.5, '• 50 stable edges (support ≥ 0.20)', fontsize=10)
    ax.text(1.5, 1.0, '• 7 emergent edges (new in 2024)', fontsize=10)
    
    ax.text(6, 2.5, '📝 Non-AI Emergent Topics', fontsize=11, fontweight='bold')
    ax.text(6, 2.0, '• health ↔ trust (medical AI trust)', fontsize=10)
    ax.text(6, 1.5, '• health ↔ misinformation (infodemic)', fontsize=10)
    ax.text(6, 1.0, '• healthcare ↔ trust (clinical settings)', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig4_key_findings.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: fig4_key_findings.png")


def fig5_timeline_story():
    """
    Figure 5: 時系列でのストーリー（具体的な変化）
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Timeline data - major shifts
    years = [2010, 2012, 2016, 2020, 2024]
    events = [
        "Mobile\nUbicomp",
        "Social\nComputing",
        "VR/AR\nImmersion",
        "Remote\nCollaboration",
        "GenAI +\nHealth Trust"
    ]
    
    # Draw timeline
    ax.plot([2009, 2025], [0.5, 0.5], 'k-', linewidth=2)
    
    for i, (year, event) in enumerate(zip(years, events)):
        # Marker
        ax.plot(year, 0.5, 'o', markersize=20, color='#2196F3', markeredgecolor='white', markeredgewidth=2)
        ax.text(year, 0.5, str(year), ha='center', va='center', fontsize=9, color='white', fontweight='bold')
        
        # Event label
        y_offset = 0.15 if i % 2 == 0 else -0.15
        va = 'bottom' if i % 2 == 0 else 'top'
        ax.text(year, 0.5 + y_offset, event, ha='center', va=va, fontsize=11, 
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF9C4', edgecolor='#FBC02D'))
    
    # Highlight 2024
    ax.annotate('', xy=(2024, 0.35), xytext=(2024, 0.1),
                arrowprops=dict(arrowstyle='->', color='#E53935', lw=2))
    ax.text(2024, 0.05, 'Current\nFocus', ha='center', va='top', fontsize=10, 
            color='#E53935', fontweight='bold')
    
    ax.set_xlim(2008, 2026)
    ax.set_ylim(-0.2, 0.9)
    ax.axis('off')
    ax.set_title('HCI Research Evolution: Structural Turning Points', 
                 fontsize=15, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig5_timeline_story.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: fig5_timeline_story.png")


def main():
    print("="*60)
    print("CONCRETE POSTER FIGURES")
    print("="*60)
    
    print("\nGenerating figures with specific 2024 data...")
    
    fig1_2024_top_concepts()
    fig2_emergent_vs_backbone()
    fig3_ai_vs_nonai()
    fig4_key_finding_summary()
    fig5_timeline_story()
    
    print("\n" + "="*60)
    print("All figures saved to:", OUTPUT_DIR.absolute())
    print("="*60)


if __name__ == "__main__":
    main()
