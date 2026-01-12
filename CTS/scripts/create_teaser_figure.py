"""
Create an improved teaser figure that intuitively explains the method.
Shows: (1) Traditional graph-based methods vs TDA, (2) H1 hole visualization,
(3) VR-Therapy example, (4) Temporal evolution.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np
from pathlib import Path

# Setup paths
FIGURES_DIR = Path(__file__).parent.parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def create_teaser_figure():
    """Create an improved teaser figure."""
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3, 
                          left=0.05, right=0.95, top=0.95, bottom=0.1)
    
    # Color scheme
    color_vr = '#2E86AB'  # Blue for VR domain
    color_therapy = '#A23B72'  # Purple for Therapy domain
    color_bridge = '#F18F01'  # Orange for bridge
    color_hole = '#FFE5B4'  # Light orange for hole
    color_edge = '#666666'  # Gray for edges
    color_fill = '#90EE90'  # Light green for filled
    
    # ========================================================================
    # Panel 1: Traditional Graph-Based Methods (Left Top)
    # ========================================================================
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(-1, 5)
    ax1.set_ylim(-1, 3)
    ax1.axis('off')
    ax1.set_title('Traditional Methods\n(Graph Density)', fontsize=12, fontweight='bold', pad=10)
    
    # VR cluster (left)
    vr_nodes = [(0.5, 1.5), (0, 0.5), (1, 0.5)]
    for x, y in vr_nodes:
        circle = Circle((x, y), 0.3, color=color_vr, ec='black', linewidth=2, zorder=3)
        ax1.add_patch(circle)
        ax1.text(x, y, 'VR', ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    # Therapy cluster (right)
    therapy_nodes = [(3.5, 1.5), (3, 0.5), (4, 0.5)]
    for x, y in therapy_nodes:
        circle = Circle((x, y), 0.3, color=color_therapy, ec='black', linewidth=2, zorder=3)
        ax1.add_patch(circle)
        ax1.text(x, y, 'Th', ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    # Dense edges within clusters
    for i, (x1, y1) in enumerate(vr_nodes):
        for j, (x2, y2) in enumerate(vr_nodes):
            if i < j:
                ax1.plot([x1, x2], [y1, y2], color=color_edge, linewidth=2, alpha=0.6, zorder=1)
    
    for i, (x1, y1) in enumerate(therapy_nodes):
        for j, (x2, y2) in enumerate(therapy_nodes):
            if i < j:
                ax1.plot([x1, x2], [y1, y2], color=color_edge, linewidth=2, alpha=0.6, zorder=1)
    
    # Sparse connection between clusters (weak signal)
    ax1.plot([1, 3], [1.5, 1.5], color=color_edge, linewidth=1, linestyle='--', alpha=0.3, zorder=1)
    ax1.text(2, 1.7, 'Weak link\n(overlooked)', ha='center', fontsize=8, style='italic', color='gray')
    
    # ========================================================================
    # Panel 2: TDA Approach - H1 Hole Detection (Right Top)
    # ========================================================================
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(-1, 5)
    ax2.set_ylim(-1, 3)
    ax2.axis('off')
    ax2.set_title('Topological Analysis\n(H₁ Hole Detection)', fontsize=12, fontweight='bold', pad=10)
    
    # Same node positions
    vr_nodes = [(0.5, 1.5), (0, 0.5), (1, 0.5)]
    therapy_nodes = [(3.5, 1.5), (3, 0.5), (4, 0.5)]
    
    # Draw nodes
    for x, y in vr_nodes:
        circle = Circle((x, y), 0.3, color=color_vr, ec='black', linewidth=2, zorder=3)
        ax2.add_patch(circle)
        ax2.text(x, y, 'VR', ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    for x, y in therapy_nodes:
        circle = Circle((x, y), 0.3, color=color_therapy, ec='black', linewidth=2, zorder=3)
        ax2.add_patch(circle)
        ax2.text(x, y, 'Th', ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    # H1 cycle: VR → intermediate → Therapy → back
    # Create a cycle path
    cycle_path = [
        (0.5, 1.5),  # VR top
        (1, 0.5),    # VR bottom-right
        (2, 0.2),    # Intermediate
        (3, 0.5),    # Therapy bottom-left
        (3.5, 1.5),  # Therapy top
        (2, 1.8),    # Intermediate top
        (0.5, 1.5)   # Back to VR top
    ]
    
    # Draw cycle edges
    for i in range(len(cycle_path) - 1):
        x1, y1 = cycle_path[i]
        x2, y2 = cycle_path[i + 1]
        ax2.plot([x1, x2], [y1, y2], color=color_edge, linewidth=2, alpha=0.6, zorder=1)
    
    # Highlight the hole (empty center)
    hole_center = (2, 1.0)
    hole = Circle(hole_center, 0.8, color=color_hole, ec=color_bridge, linewidth=3, 
                  linestyle='--', alpha=0.4, zorder=0)
    ax2.add_patch(hole)
    ax2.text(hole_center[0], hole_center[1], 'H₁ Hole\n(Structural Void)', 
             ha='center', va='center', fontsize=9, fontweight='bold', color='darkorange')
    
    # Bridge edge (the critical connection)
    bridge_start = (1, 0.5)
    bridge_end = (3, 0.5)
    arrow = FancyArrowPatch(bridge_start, bridge_end, 
                           arrowstyle='->', mutation_scale=20,
                           color=color_bridge, linewidth=4, zorder=4)
    ax2.add_patch(arrow)
    ax2.text(2, 0.1, 'Bridge Edge\n(Detected Early)', ha='center', fontsize=9, 
             fontweight='bold', color=color_bridge, bbox=dict(boxstyle='round', 
             facecolor='white', alpha=0.8, edgecolor=color_bridge, linewidth=2))
    
    # ========================================================================
    # Panel 3: Temporal Evolution (Right Top)
    # ========================================================================
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_xlim(0, 6)
    ax3.set_ylim(0, 10)
    ax3.axis('off')
    ax3.set_title('Temporal Evolution\n(VR-Therapy Example)', fontsize=12, fontweight='bold', pad=10)
    
    # Timeline
    years = [2013, 2015, 2016, 2019]
    cooc = [1, 3, 12, 25]  # Co-occurrence counts
    
    # Plot timeline
    ax3.plot(years, cooc, marker='o', linewidth=3, markersize=10, 
             color=color_bridge, zorder=3)
    
    # Fill area
    ax3.fill_between(years, cooc, alpha=0.2, color=color_bridge)
    
    # Annotations
    ax3.axvline(2013, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Detection')
    ax3.text(2013, 8, 'TDA\nDetects\nBridge', ha='center', fontsize=9, 
             fontweight='bold', color='red', bbox=dict(boxstyle='round', 
             facecolor='white', alpha=0.9, edgecolor='red', linewidth=2))
    
    ax3.axvline(2016, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax3.text(2016, 5, 'Integration\nBegins', ha='center', fontsize=9, 
             fontweight='bold', color='green', bbox=dict(boxstyle='round', 
             facecolor='white', alpha=0.9, edgecolor='green', linewidth=2))
    
    ax3.set_xlabel('Year', fontsize=10, fontweight='bold')
    ax3.set_ylabel('Co-occurrence Count', fontsize=10, fontweight='bold')
    ax3.set_xticks(years)
    ax3.grid(True, alpha=0.3, linestyle='--')
    
    # ========================================================================
    # Panel 4: Comparison - Before Integration (Bottom Left)
    # ========================================================================
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_xlim(-1, 5)
    ax4.set_ylim(-1, 3)
    ax4.axis('off')
    ax4.set_title('Before Integration (2013)\nSparse Connection', fontsize=11, fontweight='bold', pad=10)
    
    # Two separate clusters
    vr_cluster = Circle((1, 1.5), 0.8, color=color_vr, alpha=0.3, ec=color_vr, linewidth=2)
    ax4.add_patch(vr_cluster)
    ax4.text(1, 1.5, 'VR\nDomain', ha='center', va='center', fontsize=10, fontweight='bold')
    
    therapy_cluster = Circle((3.5, 1.5), 0.8, color=color_therapy, alpha=0.3, ec=color_therapy, linewidth=2)
    ax4.add_patch(therapy_cluster)
    ax4.text(3.5, 1.5, 'Therapy\nDomain', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Weak connection
    ax4.plot([1.8, 2.7], [1.5, 1.5], color=color_bridge, linewidth=3, linestyle='--', zorder=2)
    ax4.text(2.25, 1.8, 'Bridge Edge\n(Detected)', ha='center', fontsize=9, 
             fontweight='bold', color=color_bridge)
    
    # H1 hole indicator
    hole_marker = Circle((2.25, 1.5), 0.4, fill=False, ec=color_bridge, 
                         linewidth=2, linestyle=':', zorder=1)
    ax4.add_patch(hole_marker)
    
    # ========================================================================
    # Panel 5: After Integration (Bottom Middle)
    # ========================================================================
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_xlim(-1, 5)
    ax5.set_ylim(-1, 3)
    ax5.axis('off')
    ax5.set_title('After Integration (2016)\nDense Connection', fontsize=11, fontweight='bold', pad=10)
    
    # Merged cluster
    merged_cluster = Circle((2.25, 1.5), 1.5, color=color_fill, alpha=0.4, 
                           ec='green', linewidth=3)
    ax5.add_patch(merged_cluster)
    ax5.text(2.25, 1.5, 'VR-Therapy\nIntegrated\nDomain', ha='center', va='center', 
             fontsize=10, fontweight='bold', color='darkgreen')
    
    # Dense connections (triangle filled)
    nodes = [(1, 0.8), (2.25, 2.2), (3.5, 0.8)]
    for x, y in nodes:
        circle = Circle((x, y), 0.2, color='green', ec='black', linewidth=1.5, zorder=3)
        ax5.add_patch(circle)
    
    # Draw triangle (filled)
    triangle = Polygon(nodes, fill=True, color=color_fill, alpha=0.5, 
                       ec='green', linewidth=2, zorder=1)
    ax5.add_patch(triangle)
    ax5.text(2.25, 0.3, 'Triangle Filled\n(Hole Closed)', ha='center', fontsize=9, 
             fontweight='bold', color='darkgreen')
    
    # ========================================================================
    # Panel 6: Key Insight (Bottom Right)
    # ========================================================================
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    ax6.set_title('Key Insight', fontsize=12, fontweight='bold', pad=10)
    
    # Text box with key points
    insight_text = """
    \textbf{Topological Bridges} detect structural
    voids \textbf{before} edges form in the graph.
    
    \textbf{Advantage:}
    • Early detection (1--3 years ahead)
    • Structural diagnosis (not just prediction)
    • Identifies cross-domain opportunities
    
    \textbf{Example:}
    VR--Therapy bridge detected in 2013,
    integration observed in 2016.
    """
    
    ax6.text(0.1, 0.9, insight_text, transform=ax6.transAxes, 
             fontsize=10, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3, 
                      edgecolor='black', linewidth=2))
    
    # Add arrow showing advantage
    arrow = FancyArrowPatch((0.5, 0.3), (0.9, 0.3), 
                           arrowstyle='->', mutation_scale=25,
                           color=color_bridge, linewidth=3)
    ax6.add_patch(arrow)
    ax6.text(0.7, 0.2, 'Early Signal', ha='center', fontsize=10, 
             fontweight='bold', color=color_bridge)
    
    # Overall title
    fig.suptitle('Topological Bridges: Detecting Cross-Domain Connections Before They Form', 
                 fontsize=14, fontweight='bold', y=0.98)
    
    plt.savefig(FIGURES_DIR / 'teaser.png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved improved teaser figure to: {FIGURES_DIR / 'teaser.png'}")
    plt.close()

if __name__ == "__main__":
    create_teaser_figure()

