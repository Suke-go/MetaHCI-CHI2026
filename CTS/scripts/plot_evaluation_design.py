"""
Fig.3: Evaluation Design (rolling backtest timeline + candidate funnel)

This is intentionally lightweight and schematic to communicate the task definition:
- rolling backtest: train ≤ t, test in (t, t+H]
- candidate set restrictions: cross-community, c≤t=0, hard CN=0

Outputs:
  - figures/eval_design.pdf
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


PROJECT_ROOT = Path(__file__).parent.parent
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _set_vector_rcparams():
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["font.size"] = 10


def _panel_label(ax, label: str):
    ax.text(
        0.01,
        0.99,
        label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="0.7", alpha=0.9),
    )


def _draw_timeline(ax):
    _panel_label(ax, "A")
    ax.set_title("Rolling backtest (no leakage)", fontsize=12, fontweight="bold", pad=10)

    start_year = 2010
    end_year = 2019
    H = 6

    ax.set_xlim(start_year - 0.5, end_year + H + 0.8)
    ax.set_ylim(-1, (end_year - start_year) + 1)
    ax.set_yticks([])
    ax.set_xlabel("Year", fontsize=10, fontweight="bold")

    for i, t in enumerate(range(start_year, end_year + 1)):
        y = i
        # Train segment: <= t (schematic)
        ax.add_patch(Rectangle((t - 4, y - 0.3), 4, 0.6, facecolor="0.85", edgecolor="0.6"))
        ax.text(t - 2, y, "train", ha="center", va="center", fontsize=8, color="0.25")

        # Test segment: (t, t+H]
        ax.add_patch(Rectangle((t, y - 0.3), H, 0.6, facecolor="#D64550", alpha=0.18, edgecolor="#D64550"))
        ax.text(t + H / 2, y, f"test (H={H})", ha="center", va="center", fontsize=8, color="#8A1F28")

        ax.text(t - 4.3, y, f"t={t}", ha="right", va="center", fontsize=8, color="0.35")

    ax.text(
        0.02,
        0.08,
        "All features at year t are computed using papers ≤ t.",
        transform=ax.transAxes,
        fontsize=9,
        color="0.25",
    )
    ax.grid(True, axis="x", alpha=0.25, linestyle="--")


def _draw_funnel(ax):
    _panel_label(ax, "B")
    ax.set_title("Candidate set funnel (task definition)", fontsize=12, fontweight="bold", pad=10)
    ax.axis("off")

    # Schematic counts for one representative year with |V|≈500.
    V = 500
    total_pairs = V * (V - 1) // 2  # 124,750

    # These fractions are intentionally illustrative; we label as such in the figure.
    cross_frac = 0.40
    zero_cooc_frac = 0.10
    hard_frac = 0.05

    cross_pairs = int(total_pairs * cross_frac)
    zero_cooc_pairs = int(cross_pairs * zero_cooc_frac)
    hard_pairs = int(zero_cooc_pairs * hard_frac)

    stages = [
        (f"All pairs  (|V|≈{V})", total_pairs),
        ("Cross-community  C(u)≠C(v)", cross_pairs),
        ("No prior co-occurrence  c≤t=0", zero_cooc_pairs),
        ("Hard subset  CN=0", hard_pairs),
    ]

    # Draw as stacked rounded boxes (funnel-like)
    x0 = 0.08
    y0 = 0.74
    h = 0.14
    widths = [0.84, 0.70, 0.56, 0.42]
    colors = ["0.92", "#F18F01", "#D64550", "0.80"]
    edges = ["0.70", "#F18F01", "#D64550", "0.55"]
    alphas = [1.0, 0.18, 0.18, 1.0]

    for i, ((label, n), w) in enumerate(zip(stages, widths)):
        y = y0 - i * (h + 0.04)
        box = FancyBboxPatch(
            (x0 + (0.84 - w) / 2, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            facecolor=colors[i],
            edgecolor=edges[i],
            linewidth=1.6,
            alpha=alphas[i],
        )
        ax.add_patch(box)
        ax.text(0.50, y + h * 0.62, label, transform=ax.transAxes, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(0.50, y + h * 0.28, f"{n:,} candidates", transform=ax.transAxes, ha="center", va="center", fontsize=9, color="0.25")

    ax.text(
        0.5,
        0.08,
        "Counts are schematic (illustrative) to convey task hardness; exact counts vary by year/window.",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="0.25",
    )


def main():
    _set_vector_rcparams()

    fig = plt.figure(figsize=(14, 4.8))
    gs = fig.add_gridspec(1, 2, wspace=0.12, left=0.04, right=0.98, top=0.86, bottom=0.12)

    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])

    fig.suptitle("Evaluation Design: early detection on low-evidence, cross-domain pairs", fontsize=14, fontweight="bold")

    _draw_timeline(axA)
    _draw_funnel(axB)

    out = FIG_DIR / "eval_design.pdf"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved Fig.3 to: {out}")


if __name__ == "__main__":
    main()


