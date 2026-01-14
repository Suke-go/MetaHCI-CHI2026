"""
Fig.2: Method & Output (pipeline + output card)

Lightweight, explanatory diagram for the extended abstract:
- shows the end-to-end pipeline at a glance
- visually fixes what the method "outputs" (auditable prediction card)

Outputs:
  - figures/method_output.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).parent.parent
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CASE_STUDY_JSON = PROJECT_ROOT / "results" / "case_studies" / "vr_therapy_case.json"


def _set_vector_rcparams():
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["font.size"] = 10


def _box(ax, xy, w, h, title, subtitle=None, fc="white", ec="0.25"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10, fontweight="bold")
    if subtitle:
        ax.text(x + w / 2, y + h * 0.32, subtitle, ha="center", va="center", fontsize=9, color="0.25")
    return patch


def _arrow(ax, start, end, color="0.35"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="->",
            mutation_scale=14,
            linewidth=1.8,
            color=color,
        )
    )


def _load_case():
    if CASE_STUDY_JSON.exists():
        return json.loads(CASE_STUDY_JSON.read_text(encoding="utf-8"))
    return {
        "word1": "vr",
        "word2": "therapy",
        "detection_year": 2013,
        "integration_threshold": 5,
        "lead_time_years": 3,
        "cooccurrence": {"cumulative_at_detection": 0},
        "common_neighbors_at_detection": 0,
        "explanation_path": ["vr", "immersion", "pain", "rehabilitation", "therapy"],
        "note": "Toy artifact missing; run scripts/case_study_timeline.py",
    }


def _draw_output_card(ax, xy, w, h, case):
    x, y = xy
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor="white",
        edgecolor="0.25",
        linewidth=1.8,
    )
    ax.add_patch(card)

    pair_text = f"Bridge pair: {case['word1'].upper()} — {case['word2'].upper()}"
    evidence_text = (
        f"At detection: c≤t={case.get('cooccurrence', {}).get('cumulative_at_detection', 0)}, "
        f"CN={case.get('common_neighbors_at_detection', 0)}"
    )
    path = case.get("explanation_path", [])
    path_text = " → ".join(path) if path else "…"
    lead = case.get("lead_time_years", None)
    lead_text = f"Lead time (toy): {lead} years" if lead is not None else "Lead time: n/a"

    ax.text(x + 0.02, y + h - 0.08, "Output (auditable)", fontsize=11, fontweight="bold", va="top")
    ax.text(x + 0.02, y + h - 0.18, pair_text, fontsize=10, fontweight="bold", va="top")
    ax.text(x + 0.02, y + h - 0.30, "Domains: Domain A ↔ Domain B", fontsize=9.5, va="top")
    ax.text(x + 0.02, y + h - 0.40, evidence_text, fontsize=9.5, color="0.25", va="top")

    ax.text(x + 0.02, y + h - 0.56, "Cycle explanation:", fontsize=9.5, fontweight="bold", va="top")
    ax.text(x + 0.02, y + h - 0.68, path_text, fontsize=9.5, va="top")

    ax.text(x + 0.02, y + 0.06, lead_text, fontsize=9.5, color="0.25", va="bottom")


def main():
    _set_vector_rcparams()

    case = _load_case()

    fig = plt.figure(figsize=(14, 4.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.02,
        0.96,
        "Method & Output: from corpus to auditable bridge predictions",
        fontsize=14,
        fontweight="bold",
        va="top",
    )

    # Pipeline boxes (left → right)
    y = 0.45
    h = 0.26
    w = 0.12
    x0 = 0.03
    gap = 0.03

    steps = [
        ("Corpus", "papers ≤ t"),
        ("Concepts", "noun phrases"),
        ("Embedding", "Word2Vec"),
        ("kNN graph", "+ flag complex"),
        ("PH (H1)", "persistent holes"),
        ("Domains", "Louvain"),
        ("Bridges", "cross-domain edges"),
    ]

    boxes = []
    for i, (title, sub) in enumerate(steps):
        x = x0 + i * (w + gap)
        boxes.append(_box(ax, (x, y), w, h, title, sub))

    for i in range(len(boxes) - 1):
        b1 = boxes[i]
        b2 = boxes[i + 1]
        _arrow(
            ax,
            (b1.get_x() + b1.get_width(), b1.get_y() + b1.get_height() / 2),
            (b2.get_x(), b2.get_y() + b2.get_height() / 2),
        )

    # Output card on the right
    card_x = 0.78
    card_y = 0.18
    card_w = 0.20
    card_h = 0.62

    _draw_output_card(ax, (card_x, card_y), card_w, card_h, case)

    _arrow(
        ax,
        (boxes[-1].get_x() + boxes[-1].get_width(), boxes[-1].get_y() + boxes[-1].get_height() / 2),
        (card_x, card_y + card_h / 2),
        color="#D64550",
    )

    # Small note about lightweight figure
    ax.text(
        0.02,
        0.06,
        "Note: figure is schematic; the card fields correspond to the method outputs (pair, evidence-at-detection, representative-cycle explanation).",
        fontsize=9,
        color="0.25",
        va="bottom",
    )

    out = FIG_DIR / "method_output.pdf"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved Fig.2 to: {out}")


if __name__ == "__main__":
    main()


