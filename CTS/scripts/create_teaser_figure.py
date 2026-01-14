"""
Create a CHI-style teaser figure (2x3 panels, A–F) that explains Topological Bridges.

Design goal: the figure should work even without reading the text.

Notes:
- This script intentionally uses lightweight, illustrative (toy) geometry for panels A–D.
- Panels E–F use a lightweight synthetic VR–Therapy case-study artifact saved by
  `scripts/case_study_timeline.py` (results/case_studies/vr_therapy_case.json),
  to avoid expensive recomputation while still showing an evidence-like story.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np
from pathlib import Path
import json

# Setup paths
FIGURES_DIR = Path(__file__).parent.parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
CASE_STUDY_JSON = Path(__file__).parent.parent / "results" / "case_studies" / "vr_therapy_case.json"


def _set_vector_rcparams():
    # Embed fonts as TrueType in PDFs (more portable)
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["font.size"] = 10


def _panel_label(ax, label: str):
    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="0.7", alpha=0.9),
    )


def _draw_domain_cluster(ax, center, radius, color, label):
    blob = Circle(center, radius, facecolor=color, edgecolor=color, alpha=0.18, linewidth=2)
    ax.add_patch(blob)
    ax.text(center[0], center[1], label, ha="center", va="center", fontsize=10, fontweight="bold")

def create_teaser_figure():
    """Create the teaser figure (A–F) and save as vector PDF."""
    _set_vector_rcparams()

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3, 
                          left=0.05, right=0.95, top=0.95, bottom=0.1)
    
    # Color scheme
    color_A = "#2E86AB"       # Domain A (blue)
    color_B = "#F18F01"       # Domain B (orange)
    color_bridge = "#D64550"  # Bridge (red-ish)
    color_edge = "#666666"    # Graph edges
    color_hole = "#FFE7C2"    # Hole fill
    color_fill = "#90EE90"    # Filled/closed (green)
    
    # ------------------------------------------------------------------------
    # (A) Baselines: near-closure
    # ------------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(-1, 6)
    ax1.set_ylim(-1, 4)
    ax1.axis('off')
    ax1.set_title("Baselines: near-closure", fontsize=12, fontweight="bold", pad=10)
    _panel_label(ax1, "A")

    # Dense triadic closure region
    nodes = {
        "u": (1.0, 2.5),
        "v": (4.0, 2.5),
        "a": (2.3, 3.3),
        "b": (2.8, 1.7),
        "c": (3.1, 3.4),
        "d": (2.1, 1.6),
        "e": (3.0, 2.5),
    }
    # Shared-neighbor cloud
    for name in ["a", "b", "c", "d", "e"]:
        x, y = nodes[name]
        ax1.add_patch(Circle((x, y), 0.22, facecolor="0.85", edgecolor="0.3", linewidth=1))
    # u, v endpoints
    for name, col in [("u", color_A), ("v", color_A)]:
        x, y = nodes[name]
        ax1.add_patch(Circle((x, y), 0.28, facecolor=col, edgecolor="black", linewidth=2, zorder=3))
        ax1.text(x, y, name, ha="center", va="center", fontsize=10, fontweight="bold", color="white")

    # Many triangles via shared neighbors
    edges = [("u", "a"), ("u", "d"), ("u", "e"), ("v", "c"), ("v", "b"), ("v", "e"), ("a", "e"), ("c", "e")]
    for p, q in edges:
        x1, y1 = nodes[p]
        x2, y2 = nodes[q]
        ax1.plot([x1, x2], [y1, y2], color=color_edge, linewidth=2, alpha=0.6)

    ax1.text(
        0.5,
        0.3,
        "Many shared neighbors →\ntriadic closure is easy",
        transform=ax1.transAxes,
        fontsize=9,
        color="0.25",
    )
    
    # ------------------------------------------------------------------------
    # (B) Our target: low-evidence, cross-domain, non-edge
    # ------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(-1, 6)
    ax2.set_ylim(-1, 4)
    ax2.axis('off')
    ax2.set_title("Our target: low-evidence non-edge", fontsize=12, fontweight="bold", pad=10)
    _panel_label(ax2, "B")

    _draw_domain_cluster(ax2, center=(1.4, 2.2), radius=1.2, color=color_A, label="Domain A")
    _draw_domain_cluster(ax2, center=(4.4, 2.2), radius=1.2, color=color_B, label="Domain B")

    # Two endpoint concepts (unconnected)
    ax2.add_patch(Circle((1.0, 1.2), 0.26, facecolor=color_A, edgecolor="black", linewidth=2))
    ax2.text(1.0, 1.2, "u", ha="center", va="center", fontsize=10, fontweight="bold", color="white")
    ax2.add_patch(Circle((4.8, 1.2), 0.26, facecolor=color_B, edgecolor="black", linewidth=2))
    ax2.text(4.8, 1.2, "v", ha="center", va="center", fontsize=10, fontweight="bold", color="white")

    ax2.plot([1.0, 4.8], [1.2, 1.2], color="0.5", linewidth=2, linestyle="--", alpha=0.6)
    ax2.text(
        0.5,
        0.18,
        "cross-community, c≤t=0, CN=0",
        transform=ax2.transAxes,
        fontsize=9,
        color="0.25",
    )
    
    # ------------------------------------------------------------------------
    # (C) Topology appears: persistent H1 hole (toy) + mini persistence cue
    # ------------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_xlim(-1, 6)
    ax3.set_ylim(-1, 4)
    ax3.axis('off')
    ax3.set_title("Topology appears: persistent $H_1$", fontsize=12, fontweight="bold", pad=10)
    _panel_label(ax3, "C")

    # Draw a loop with a shaded hole
    loop = [(0.2, 2.2), (1.6, 3.2), (3.0, 2.6), (3.6, 1.2), (2.0, 0.8), (0.6, 1.2), (0.2, 2.2)]
    for (x1, y1), (x2, y2) in zip(loop[:-1], loop[1:]):
        ax3.plot([x1, x2], [y1, y2], color=color_edge, linewidth=3, alpha=0.65)

    hole = Circle((1.9, 2.0), 1.0, facecolor=color_hole, edgecolor=color_bridge, linewidth=2.5, alpha=0.6)
    ax3.add_patch(hole)
    ax3.text(1.9, 2.0, "H1 hole\n(structural void)", ha="center", va="center", fontsize=9, fontweight="bold", color="0.25")

    # mini “barcode”: one persistent bar
    ax3.plot([4.2, 5.6], [2.9, 2.9], color=color_bridge, linewidth=5)
    ax3.plot([4.2, 4.2], [2.8, 3.0], color="0.2", linewidth=1)
    ax3.plot([5.6, 5.6], [2.8, 3.0], color="0.2", linewidth=1)
    ax3.text(4.9, 3.15, "persistence ≥ τ", ha="center", fontsize=9, color="0.25")
    
    # ------------------------------------------------------------------------
    # (D) Bridge extraction: representative cycle & cross-community edge
    # ------------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_xlim(-1, 6)
    ax4.set_ylim(-1, 4)
    ax4.axis('off')
    ax4.set_title("Bridge extraction (auditable)", fontsize=12, fontweight="bold", pad=10)
    _panel_label(ax4, "D")

    # Representative cycle edges (toy)
    pts = {
        "vr": (0.8, 2.8),
        "imm": (1.8, 3.3),
        "pain": (3.0, 3.0),
        "rehab": (4.2, 2.2),
        "therapy": (4.8, 1.2),
        "back": (2.0, 1.0),
    }
    cycle = ["vr", "imm", "pain", "rehab", "therapy", "back", "vr"]
    for a, b in zip(cycle[:-1], cycle[1:]):
        x1, y1 = pts[a]
        x2, y2 = pts[b]
        ax4.plot([x1, x2], [y1, y2], color=color_edge, linewidth=3, alpha=0.6)

    # Highlight cross-community “bridge edge” (toy) on the cycle
    bridge_start = pts["back"]
    bridge_end = pts["therapy"]
    ax4.add_patch(
        FancyArrowPatch(
            bridge_start,
            bridge_end,
            arrowstyle="->",
            mutation_scale=18,
            color=color_bridge,
            linewidth=4,
        )
    )
    ax4.text(0.5, 0.18, "Bridge = cross-community edge\non a representative cycle", transform=ax4.transAxes, fontsize=9, color="0.25")
    
    # ------------------------------------------------------------------------
    # (E) Output card: prediction + explanation path (from toy artifact)
    # ------------------------------------------------------------------------
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_xlim(0, 1)
    ax5.set_ylim(0, 1)
    ax5.axis('off')
    ax5.set_title("Auditable output (card)", fontsize=12, fontweight="bold", pad=10)
    _panel_label(ax5, "E")

    if CASE_STUDY_JSON.exists():
        case = json.loads(CASE_STUDY_JSON.read_text(encoding="utf-8"))
    else:
        case = {
            "word1": "vr",
            "word2": "therapy",
            "detection_year": 2013,
            "common_neighbors_at_detection": 0,
            "cooccurrence": {"cumulative_at_detection": 0},
            "lead_time_years": 3,
            "explanation_path": ["vr", "immersion", "pain", "rehabilitation", "therapy"],
        }

    card = FancyBboxPatch(
        (0.05, 0.10),
        0.90,
        0.78,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor="white",
        edgecolor="0.3",
        linewidth=1.8,
    )
    ax5.add_patch(card)

    pair_text = f"Bridge pair: {case['word1'].upper()} — {case['word2'].upper()}"
    evidence_text = f"At detection: c≤t={case['cooccurrence'].get('cumulative_at_detection', 0)}, CN={case.get('common_neighbors_at_detection', 0)}"
    path = case.get("explanation_path", [])
    mid = " → ".join(path) if path else "vr → ... → therapy"
    lead = case.get("lead_time_years", None)
    lead_text = f"Lead time (toy): {lead} years" if lead is not None else "Lead time: n/a"

    ax5.text(0.09, 0.82, pair_text, transform=ax5.transAxes, fontsize=11, fontweight="bold")
    ax5.text(0.09, 0.70, "Domains: Domain A ↔ Domain B", transform=ax5.transAxes, fontsize=10)
    ax5.text(0.09, 0.58, evidence_text, transform=ax5.transAxes, fontsize=10, color="0.25")
    ax5.text(0.09, 0.44, "Cycle explanation:", transform=ax5.transAxes, fontsize=10, fontweight="bold")
    ax5.text(0.09, 0.34, mid, transform=ax5.transAxes, fontsize=10)
    ax5.text(0.09, 0.20, lead_text, transform=ax5.transAxes, fontsize=10, color="0.25")
    
    # ------------------------------------------------------------------------
    # (F) Temporal realization: detected → integrated later (toy series)
    # ------------------------------------------------------------------------
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_title("Detected early → integrated later", fontsize=12, fontweight="bold", pad=10)
    _panel_label(ax6, "F")

    ax6.set_xlim(2009.5, 2020.5)
    ax6.set_ylim(0, 30)
    ax6.grid(True, alpha=0.25, linestyle="--")

    years = list(range(2010, 2021))
    if CASE_STUDY_JSON.exists():
        case = json.loads(CASE_STUDY_JSON.read_text(encoding="utf-8"))
        by_year = case.get("cooccurrence", {}).get("by_year", {})
        counts = [int(by_year.get(str(y), 0)) for y in years]
        det_year = int(case.get("detection_year", 2013))
        thr = int(case.get("integration_threshold", 5))
        int_year = case.get("first_integration_year", None)
    else:
        counts = [0, 0, 0, 0, 1, 3, 7, 12, 18, 23, 28]
        det_year = 2013
        thr = 5
        int_year = 2016

    ax6.plot(years, counts, marker="o", linewidth=2.5, color=color_bridge)
    ax6.fill_between(years, counts, alpha=0.15, color=color_bridge)
    ax6.axhline(thr, color="0.25", linestyle="--", linewidth=1.5)
    ax6.text(2010.1, thr + 0.8, f"θ={thr}", fontsize=9, color="0.25")

    ax6.axvline(det_year, color="red", linestyle="--", linewidth=2, alpha=0.7)
    ax6.text(det_year, 27, "Detected", ha="center", fontsize=9, fontweight="bold", color="red")
    if int_year is not None:
        ax6.axvline(int(int_year), color="green", linestyle="--", linewidth=2, alpha=0.7)
        ax6.text(int(int_year), 22, "Integrated", ha="center", fontsize=9, fontweight="bold", color="green")

    ax6.set_xlabel("Year", fontsize=10, fontweight="bold")
    ax6.set_ylabel("Co-occurrence count", fontsize=10, fontweight="bold")
    
    # Overall title
    fig.suptitle(
        "Topological Bridges: early, auditable signals of cross-domain integration",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    out_pdf = FIGURES_DIR / "teaser.pdf"
    plt.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    print(f"Saved teaser figure to: {out_pdf}")
    plt.close()

if __name__ == "__main__":
    create_teaser_figure()


