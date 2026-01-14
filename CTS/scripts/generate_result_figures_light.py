"""
Lightweight results figures for the EA (no heavy recomputation).

Creates:
- figures/precision_at_50.pdf (vector) from summary numbers in chi_ea.tex
- figures/leadtime_km.pdf (PDF wrapper around existing PNG)
- figures/detection_evidence_distributions.pdf (PDF wrapper around existing PNG)

Rationale:
The user requested focusing on communicative figures without expensive reruns.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).parent.parent
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

HARD_SUBSET_PATH = PROJECT_ROOT / "results" / "revised_evaluation" / "hard_subset_precision.json"


def _set_vector_rcparams():
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["font.size"] = 10


def _parse_hard_subset_means() -> Dict[str, float]:
    """
    Compute mean precision@50 on the hard subset, excluding windows with zero hard candidates.
    """
    if not HARD_SUBSET_PATH.exists():
        return {}
    data = json.loads(HARD_SUBSET_PATH.read_text(encoding="utf-8"))
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for w in data.get("window_results", []):
        methods = w.get("methods", {})
        for m, stats in methods.items():
            hard_n = int(stats.get("hard_subset_count", 0))
            if hard_n <= 0:
                continue
            p = float(stats.get("precision_at_50", 0.0))
            sums[m] = sums.get(m, 0.0) + p
            counts[m] = counts.get(m, 0) + 1
    return {m: (sums[m] / counts[m]) for m in sums if counts.get(m, 0) > 0}


def _full_summary_numbers() -> Dict[str, Tuple[float, float, float]]:
    """
    Full-candidate Precision@50 summary (Mean [95% CI]) taken from chi_ea.tex Table~\\ref{tab:baseline-comparison}.
    Values are in percent points (0–100).
    """
    return {
        "Random": (2.67, 1.33, 4.00),
        "Semantic×Under-cooc": (8.44, 5.33, 12.00),
        "Link prediction": (91.11, 89.33, 92.89),
        "Louvain cross-edges": (82.00, 79.11, 85.11),
        "H1 bridges (ours)": (69.56, 63.11, 76.22),
    }


def make_precision_plot():
    _set_vector_rcparams()

    full = _full_summary_numbers()
    hard_means = _parse_hard_subset_means()

    order = ["Random", "Semantic×Under-cooc", "Link prediction", "Louvain cross-edges", "H1 bridges (ours)"]
    full_means = [full[k][0] for k in order]
    full_ci_low = [full[k][1] for k in order]
    full_ci_high = [full[k][2] for k in order]

    # Map hard-subset keys from the JSON to display labels
    hard_map = {
        "semantic_under_cooc": "Semantic×Under-cooc",
        "link_prediction": "Link prediction",
        "louvain_cross": "Louvain cross-edges",
        "h1_bridges": "H1 bridges (ours)",
    }
    hard_vals = {hard_map[k]: v for k, v in hard_means.items() if k in hard_map}
    hard_means_ordered = [hard_vals.get(k, np.nan) for k in order]

    x = np.arange(len(order))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10, 3.6))

    # Full (with CI)
    yerr = np.array(
        [
            np.array(full_means) - np.array(full_ci_low),
            np.array(full_ci_high) - np.array(full_means),
        ]
    )
    ax.bar(x - width / 2, full_means, width, label="Full candidate", color="0.75", edgecolor="0.25")
    ax.errorbar(x - width / 2, full_means, yerr=yerr, fmt="none", ecolor="0.2", capsize=3, linewidth=1.2)

    # Hard subset (means only, if available)
    ax.bar(x + width / 2, hard_means_ordered, width, label="Hard subset (CN=0)", color="#D64550", alpha=0.25, edgecolor="#D64550")

    ax.set_ylabel("Precision@50 (%)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=18, ha="right")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax.set_title("Early bridge performance (H=6, θ=5; cross-community, c≤t=0)", fontweight="bold", fontsize=12)
    ax.text(
        0.99,
        0.02,
        "Hard-subset bars use mean over windows with ≥1 hard candidate (lightweight summary).",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="0.25",
    )

    out = FIG_DIR / "precision_at_50.pdf"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out}")


def _png_to_pdf(png_path: Path, pdf_path: Path):
    if not png_path.exists():
        print(f"Skip (missing): {png_path}")
        return
    img = plt.imread(png_path)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.imshow(img)
    ax.axis("off")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {pdf_path}")


def main():
    make_precision_plot()

    _png_to_pdf(FIG_DIR / "leadtime_km.png", FIG_DIR / "leadtime_km.pdf")
    _png_to_pdf(FIG_DIR / "detection_evidence_distributions.png", FIG_DIR / "detection_evidence_distributions.pdf")


if __name__ == "__main__":
    main()


