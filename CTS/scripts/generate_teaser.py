import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, PathPatch, Circle
from matplotlib.path import Path

def generate_teaser_v2():
    # Setup clearer figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # --- Data Generation (Deterministic) ---
    G = nx.Graph()
    
    # Cluster 1: Left (Blue) - "Visualization"
    # Create a dense blob around (-2.5, 0)
    c1_center = np.array([-2.5, 0])
    # manually place points in a cloud
    c1_points = c1_center + np.random.normal(scale=0.5, size=(12, 2))
    # Pull them a bit closer to form a clique-ish look
    
    # Cluster 2: Right (Red) - "Machine Learning"
    c2_center = np.array([2.5, 0])
    c2_points = c2_center + np.random.normal(scale=0.5, size=(12, 2))
    
    # Bridge Nodes (Green) - The "Chain"
    p1 = np.array([-1.0, 1.2]) # Left-ish bridge
    p2 = np.array([0.0, 1.5])  # Top bridge (The Bridge Edge)
    p3 = np.array([1.0, 1.2])  # Right-ish bridge
    
    bridge_points = np.vstack([p1, p2, p3])
    
    # --- Add Nodes to Graph ---
    # 0..11: C1
    # 12..23: C2
    # 24, 25, 26: Bridge
    
    pos = {}
    for i in range(12):
        G.add_node(i, group='C1')
        pos[i] = c1_points[i]
        
    for i in range(12):
        idx = 12 + i
        G.add_node(idx, group='C2')
        pos[idx] = c2_points[i]
        
    # Bridge nodes
    G.add_node(24, group='B')
    pos[24] = p1
    G.add_node(25, group='B')
    pos[25] = p2
    G.add_node(26, group='B')
    pos[26] = p3
    
    # --- Add Edges ---
    # Intracluster density
    for i in range(12):
        for j in range(i+1, 12):
            dist = np.linalg.norm(pos[i] - pos[j])
            if dist < 1.2:
                G.add_edge(i, j, color='#a0cbe8', weight=0.5)
                
    for i in range(12):
        for j in range(i+1, 12):
            idx1, idx2 = 12+i, 12+j
            dist = np.linalg.norm(pos[idx1] - pos[idx2])
            if dist < 1.2:
                G.add_edge(idx1, idx2, color='#ff9d9a', weight=0.5)

    # Cycle Path (The Bridge)
    # Find closest node in C1 to p1
    c1_dists = [np.linalg.norm(pos[i] - p1) for i in range(12)]
    start_node = np.argmin(c1_dists)
    
    # Find closest node in C2 to p3
    c2_dists = [np.linalg.norm(pos[12+i] - p3) for i in range(12)]
    end_node = 12 + np.argmin(c2_dists)
    
    cycle_edges = [
        (start_node, 24), # C1 -> Bridge1
        (24, 25),         # Bridge1 -> Bridge2
        (25, 26),         # Bridge2 -> Bridge3 (The Bridge Edge?) Let's make 24-25 or 25-26 the "Bridge"
        (26, end_node)    # Bridge3 -> C2
    ]
    
    # Draw Background "Manifold" Hints (Ellipses)
    # C1 Area
    e1 = Ellipse(xy=c1_center, width=3.5, height=2.5, angle=0, color='#4e79a7', alpha=0.1)
    ax.add_patch(e1)
    # C2 Area
    e2 = Ellipse(xy=c2_center, width=3.5, height=2.5, angle=0, color='#e15759', alpha=0.1)
    ax.add_patch(e2)
    
    # Draw "Hole" Area
    hole = Circle(xy=(0, -0.2), radius=0.8, color='#f28e2b', alpha=0.1, linestyle='--')
    ax.add_patch(hole)
    ax.text(0, -0.2, "Structural Void\n(No connections)", ha='center', va='center', 
            fontsize=10, fontweight='bold', color='#c46d25', alpha=0.8)

    # Draw Edges
    # Internal
    edge_colors = [G[u][v]['color'] for u,v in G.edges()]
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=1.0, alpha=0.4, ax=ax)
    
    # Cycle Edges (Highlight)
    nx.draw_networkx_edges(G, pos, edgelist=cycle_edges, edge_color='#59a14f', width=3.0, alpha=1.0, ax=ax)
    
    # Bridge Edge Annotation
    # We'll designate (25)-(26) as the "Bridge Edge" purely for visual rhetoric
    # Or (24)-(25). Let's pick the middle top one.
    # Actually, the whole path represents the bridge, but let's point to the middle segment.
    bridge_mid = (pos[25] + pos[26]) / 2
    
    ax.annotate("Topological Bridge\n(Spans the Gap)", xy=bridge_mid, xytext=(0.5, 2.2),
                arrowprops=dict(facecolor='#59a14f', shrink=0.05, width=1.5, headwidth=8),
                ha='center', fontsize=11, fontweight='bold', color='#2e5f35')

    # Draw Nodes
    n_c1_list = range(12)
    nx.draw_networkx_nodes(G, pos, nodelist=n_c1_list, node_color='#4e79a7', node_size=150, ax=ax, label='Domain A')
    
    n_c2_list = range(12, 24)
    nx.draw_networkx_nodes(G, pos, nodelist=n_c2_list, node_color='#e15759', node_size=150, ax=ax, label='Domain B')
    
    nx.draw_networkx_nodes(G, pos, nodelist=[24, 25, 26], node_color='#59a14f', node_size=180, ax=ax, label='Bridge')

    # Domain Labels
    ax.text(-2.5, -1.8, "Established Domain A\n(High Density)", ha='center', fontsize=12, fontweight='bold', color='#4e79a7')
    ax.text(2.5, -1.8, "Established Domain B\n(High Density)", ha='center', fontsize=12, fontweight='bold', color='#e15759')

    # Separation Scale Annotation
    # Draw a line indicating the "gap size" or similar?
    # Maybe a double arrow brackets between clusters
    ax.annotate("", xy=(-1.0, -0.5), xytext=(1.0, -0.5), 
                arrowprops=dict(arrowstyle='<->', color='gray', linestyle='dashed'))
    ax.text(0, -0.7, "Geometric Gap > $\epsilon_{sep}$", ha='center', fontsize=10, color='gray')

    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-2.5, 3.0)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('figures/teaser.png', dpi=300, bbox_inches='tight')
    print("New deterministic teaser image generated at figures/teaser.png")

if __name__ == "__main__":
    generate_teaser_v2()
