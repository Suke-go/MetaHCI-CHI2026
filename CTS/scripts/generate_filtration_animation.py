"""
Filtration Animation Generator
==============================
Creates an animated GIF showing how holes form and get filled
as the epsilon threshold increases.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon
import numpy as np
from pathlib import Path
import imageio
import os

OUTPUT_DIR = Path("results/poster_figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Concept positions (fixed layout)
CONCEPTS = {
    "AI": (0.2, 0.8),
    "trust": (0.5, 0.9),
    "health": (0.8, 0.7),
    "privacy": (0.15, 0.4),
    "VR": (0.5, 0.3),
    "immersion": (0.85, 0.35),
}

# Distances between concepts (simulated)
DISTANCES = {
    ("AI", "trust"): 0.18,
    ("trust", "health"): 0.25,
    ("AI", "health"): 0.45,
    ("AI", "privacy"): 0.35,
    ("privacy", "VR"): 0.22,
    ("VR", "immersion"): 0.15,
    ("health", "immersion"): 0.38,
    ("trust", "VR"): 0.40,
    ("AI", "VR"): 0.42,
    ("privacy", "trust"): 0.48,
    ("privacy", "health"): 0.50,
    ("privacy", "immersion"): 0.55,
    ("health", "VR"): 0.32,
    ("trust", "immersion"): 0.44,
}


def get_edges_at_epsilon(epsilon):
    """Return edges that exist at given epsilon threshold."""
    edges = []
    for (c1, c2), d in DISTANCES.items():
        if d <= epsilon:
            edges.append((c1, c2))
    return edges


def get_triangles_at_epsilon(epsilon):
    """Return triangles (3 mutually connected concepts) at given epsilon."""
    edges = get_edges_at_epsilon(epsilon)
    edge_set = set(frozenset(e) for e in edges)
    
    triangles = []
    concepts = list(CONCEPTS.keys())
    for i, c1 in enumerate(concepts):
        for j, c2 in enumerate(concepts):
            if j <= i:
                continue
            for k, c3 in enumerate(concepts):
                if k <= j:
                    continue
                # Check if all three pairs are connected
                if (frozenset((c1, c2)) in edge_set and
                    frozenset((c2, c3)) in edge_set and
                    frozenset((c1, c3)) in edge_set):
                    triangles.append((c1, c2, c3))
    return triangles


def count_h1_holes(edges, triangles):
    """
    Simplified H1 calculation: loops that aren't filled by triangles.
    This is a rough approximation for visualization purposes.
    """
    # Count cycles of length 3-4 that aren't triangles
    n_edges = len(edges)
    n_triangles = len(triangles)
    
    # Euler characteristic approximation
    # For a simplicial complex: V - E + F
    # H1 roughly = E - V - T + 1 for connected complex
    n_vertices = len(set(c for e in edges for c in e))
    
    if n_edges == 0:
        return 0
    
    # Rough estimate: more edges than vertices+triangles = holes
    estimated_holes = max(0, n_edges - n_vertices - n_triangles + 1)
    return estimated_holes


def create_frame(epsilon, frame_num):
    """Create a single frame of the animation."""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0.1, 1.05)
    ax.set_aspect('equal')
    ax.axis('off')
    
    edges = get_edges_at_epsilon(epsilon)
    triangles = get_triangles_at_epsilon(epsilon)
    holes = count_h1_holes(edges, triangles)
    
    # Draw triangles (filled regions)
    for tri in triangles:
        pts = [CONCEPTS[c] for c in tri]
        polygon = Polygon(pts, alpha=0.2, facecolor='lightblue', edgecolor='none')
        ax.add_patch(polygon)
    
    # Draw edges
    for c1, c2 in edges:
        x1, y1 = CONCEPTS[c1]
        x2, y2 = CONCEPTS[c2]
        ax.plot([x1, x2], [y1, y2], 'b-', linewidth=2.5, zorder=1)
    
    # Draw concept nodes
    for name, (x, y) in CONCEPTS.items():
        ax.scatter(x, y, s=400, c='#2196F3', zorder=3, edgecolors='white', linewidths=2)
        ax.text(x, y - 0.08, name, ha='center', va='top', fontsize=11, fontweight='bold')
    
    # Title and info
    ax.set_title(f'Filtration: epsilon = {epsilon:.2f}', fontsize=16, fontweight='bold', pad=20)
    
    # Info box
    info_text = f"Edges: {len(edges)}   Triangles: {len(triangles)}   H1 holes: {holes}"
    ax.text(0.5, 0.02, info_text, transform=ax.transAxes, ha='center', fontsize=12,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Legend for epsilon
    ax.axhline(y=0.98, xmin=0.1, xmax=0.1 + epsilon * 0.8, color='green', linewidth=8, alpha=0.7)
    ax.text(0.05, 0.98, '0', ha='center', va='center', fontsize=10)
    ax.text(0.95, 0.98, '1', ha='center', va='center', fontsize=10)
    ax.text(0.5, 1.02, 'Distance threshold (epsilon)', ha='center', va='bottom', fontsize=10)
    
    # Highlight holes if present
    if holes > 0 and len(edges) >= 3:
        ax.text(0.5, 0.95, f'Hole detected!', ha='center', fontsize=14, color='red',
                fontweight='bold', transform=ax.transAxes)
    
    plt.tight_layout()
    
    # Save frame
    frame_path = OUTPUT_DIR / f"frame_{frame_num:03d}.png"
    plt.savefig(frame_path, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return str(frame_path)


def create_animation():
    """Generate the full animation as GIF."""
    print("Generating filtration animation...")
    
    # Epsilon values for animation
    epsilons = np.concatenate([
        np.linspace(0, 0.15, 5),      # Start slow
        np.linspace(0.15, 0.30, 10),  # Key region where edges form
        np.linspace(0.30, 0.45, 10),  # Holes form and get filled
        np.linspace(0.45, 0.60, 5),   # End
    ])
    
    frame_paths = []
    for i, eps in enumerate(epsilons):
        path = create_frame(eps, i)
        frame_paths.append(path)
        print(f"  Frame {i+1}/{len(epsilons)}: epsilon={eps:.2f}")
    
    # Create GIF
    print("\nCreating GIF...")
    images = [imageio.imread(p) for p in frame_paths]
    
    gif_path = OUTPUT_DIR / "filtration_animation.gif"
    imageio.mimsave(gif_path, images, duration=0.3, loop=0)
    
    # Also save key frames as static images
    key_epsilons = [0.0, 0.20, 0.35, 0.50]
    for i, eps in enumerate(key_epsilons):
        create_frame(eps, 100 + i)
    
    # Cleanup temp frames
    for p in frame_paths:
        try:
            os.remove(p)
        except:
            pass
    
    print(f"\nAnimation saved to: {gif_path}")
    print(f"Key frames saved as: frame_100.png - frame_103.png")
    
    return gif_path


if __name__ == "__main__":
    create_animation()
