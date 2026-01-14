"""
Plot detection-time evidence distributions and lead-time survival curves
for Task A (non-edge, cross-community) using the revised evaluation outputs.

This script reads `results/revised_evaluation/multi_window_evaluation.json`
and reconstructs the graphs/co-occurrence statistics per window, reusing
helper functions from `revised_baseline_comparison.py`.

It produces two figures expected by `chi_ea.tex`:
  - figures/detection_evidence_distributions.png
  - figures/leadtime_km.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from revised_baseline_comparison import (  # type: ignore
    load_word2vec_model,
    get_vocabulary,
    compute_distance_matrix,
    compute_similarity_matrix,
    build_knn_graph,
    load_cooccurrence_data,
)


PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_PATH = PROJECT_ROOT / "results" / "revised_evaluation" / "multi_window_evaluation.json"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


TARGET_METHODS = [
    "h1_bridges",
    "link_prediction",
    "louvain_cross",
    "semantic_under_cooc",
]

METHOD_LABELS = {
    "h1_bridges": "H1 bridges",
    "link_prediction": "Link prediction",
    "louvain_cross": "Louvain cross-edges",
    "semantic_under_cooc": "Semantic×Under-cooc",
}

METHOD_COLORS = {
    "h1_bridges": "C1",
    "link_prediction": "C0",
    "louvain_cross": "C2",
    "semantic_under_cooc": "0.5",  # gray
}


def load_multi_window_results() -> Dict:
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_vocab_and_graph(base_year: int, k: int = 15) -> Tuple[List[str], nx.Graph]:
    """Reconstruct the vocabulary and k-NN graph as in run_evaluation."""
    model = load_word2vec_model(base_year)
    words = get_vocabulary(model, min_count=5)

    # Limit to top 500 words by frequency (same heuristic as run_evaluation)
    if len(words) > 500:
        word_counts = [(w, model.wv.get_vecattr(w, "count")) for w in words]
        word_counts.sort(key=lambda x: -x[1])
        words = [w for w, _ in word_counts[:500]]

    dist_matrix = compute_distance_matrix(words, model)
    G = build_knn_graph(dist_matrix, words, k=k)
    return words, G


def load_cumulative_cooccurrence(base_year: int, words: List[str]) -> Dict[Tuple[str, str], int]:
    """Compute cumulative co-occurrence counts up to and including base_year."""
    word_set = set(words)
    cumulative: Dict[Tuple[str, str], int] = {}

    # CHI corpus starts effectively around 1999 in this project, but we are conservative.
    start_year = 1999
    for year in range(start_year, base_year + 1):
        yearly_cooc, _ = load_cooccurrence_data(year, words)
        for (w1, w2), c in yearly_cooc.items():
            if w1 in word_set and w2 in word_set:
                pair = (min(w1, w2), max(w1, w2))
                cumulative[pair] = cumulative.get(pair, 0) + c
    return cumulative


def load_future_cooccurrence_by_year(
    base_year: int,
    future_year: int,
    words: List[str],
) -> Dict[int, Dict[Tuple[str, str], int]]:
    """Load single-year co-occurrence dictionaries for years in (base_year, future_year]."""
    cooc_by_year: Dict[int, Dict[Tuple[str, str], int]] = {}
    for year in range(base_year + 1, future_year + 1):
        yearly_cooc, _ = load_cooccurrence_data(year, words)
        cooc_by_year[year] = yearly_cooc
    return cooc_by_year


def collect_detection_evidence():
    """Aggregate detection-time evidence metrics across windows and methods."""
    data = load_multi_window_results()
    metrics = {
        m: {"c_le_t": [], "common_neighbors": [], "graph_distance": []}
        for m in TARGET_METHODS
    }

    for window in data["window_results"]:
        base_year = window["base_year"]
        future_year = window["future_year"]

        words, G = build_vocab_and_graph(base_year, k=15)
        word_to_idx = {w: i for i, w in enumerate(words)}

        # Cumulative co-occurrence up to base_year
        cum_cooc = load_cumulative_cooccurrence(base_year, words)

        for method_name in TARGET_METHODS:
            if method_name not in window["methods"]:
                continue
            edges = window["methods"][method_name]["edges"]

            for w1, w2 in edges:
                if w1 not in word_to_idx or w2 not in word_to_idx:
                    continue

                pair = (min(w1, w2), max(w1, w2))
                c_val = cum_cooc.get(pair, 0)

                u = word_to_idx[w1]
                v = word_to_idx[w2]

                # Common neighbors in k-NN graph
                try:
                    neighbors_u = set(G.neighbors(u))
                    neighbors_v = set(G.neighbors(v))
                except nx.NetworkXError:
                    continue
                cn = len(neighbors_u & neighbors_v)

                # Shortest-path distance
                try:
                    dist = nx.shortest_path_length(G, source=u, target=v)
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    dist = np.inf

                metrics[method_name]["c_le_t"].append(c_val)
                metrics[method_name]["common_neighbors"].append(cn)
                metrics[method_name]["graph_distance"].append(dist)

    return metrics


def plot_detection_evidence(metrics: Dict[str, Dict[str, List[float]]]):
    """Create detection_evidence_distributions.png from aggregated metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))

    # Panel 1: current co-occurrence (log1p scale)
    ax = axes[0]
    for m in TARGET_METHODS:
        vals = np.array(metrics[m]["c_le_t"], dtype=float)
        if vals.size == 0:
            continue
        ax.hist(
            np.log1p(vals),
            bins=20,
            alpha=0.4,
            density=True,
            label=METHOD_LABELS[m],
            color=METHOD_COLORS[m],
        )
    ax.set_xlabel(r"$\log(1 + c_{\leq t})$")
    ax.set_ylabel("Density")
    ax.setTitle = None
    ax.set_title("Current co-occurrence $c_{\\leq t}$", fontsize=9)

    # Panel 2: common neighbors
    ax = axes[1]
    for m in TARGET_METHODS:
        vals = np.array(metrics[m]["common_neighbors"], dtype=float)
        if vals.size == 0:
            continue
        ax.hist(
            vals,
            bins=range(0, int(vals.max()) + 2 if np.isfinite(vals).any() else 3),
            alpha=0.4,
            density=True,
            label=METHOD_LABELS[m],
            color=METHOD_COLORS[m],
        )
    ax.set_xlabel(r"Common neighbors $|\Gamma(u)\cap\Gamma(v)|$")
    ax.set_title("Common neighbors", fontsize=9)
    ax.set_yticks([])

    # Panel 3: graph distance (cap at, say, 6 for visualization)
    ax = axes[2]
    max_cap = 6
    for m in TARGET_METHODS:
        vals = np.array(metrics[m]["graph_distance"], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        vals = np.clip(vals, 1, max_cap)
        ax.hist(
            vals,
            bins=range(1, max_cap + 2),
            alpha=0.4,
            density=True,
            label=METHOD_LABELS[m],
            color=METHOD_COLORS[m],
        )
    ax.set_xlabel("Shortest-path length in $k$-NN graph")
    ax.set_title("Graph distance", fontsize=9)
    ax.set_yticks([])

    axes[0].legend(fontsize=8, frameon=False)
    plt.tight_layout()
    out_path = FIG_DIR / "detection_evidence_distributions.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved detection evidence figure to {out_path}")


def compute_leadtime_survival(
    data: Dict,
    horizon: int = 6,
    integration_threshold: int = 5,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute simple Kaplan–Meier-style survival curves for each method."""
    durations: Dict[str, List[int]] = {m: [] for m in TARGET_METHODS}
    events: Dict[str, List[int]] = {m: [] for m in TARGET_METHODS}

    for window in data["window_results"]:
        base_year = window["base_year"]
        future_year = window["future_year"]
        H = future_year - base_year
        if H <= 0:
            continue

        words, _ = build_vocab_and_graph(base_year, k=15)
        word_set = set(words)
        # Pre-load future co-occurrence by year
        cooc_by_year = load_future_cooccurrence_by_year(base_year, future_year, words)

        for method_name in TARGET_METHODS:
            if method_name not in window["methods"]:
                continue
            edges = window["methods"][method_name]["edges"]

            for w1, w2 in edges:
                if w1 not in word_set or w2 not in word_set:
                    continue
                pair = (min(w1, w2), max(w1, w2))

                # Compute first-hit time
                t_hit = None
                for tau in range(1, H + 1):
                    year = base_year + tau
                    cooc_year = cooc_by_year.get(year, {})
                    if cooc_year.get(pair, 0) >= integration_threshold:
                        t_hit = tau
                        break

                if t_hit is None:
                    durations[method_name].append(H)
                    events[method_name].append(0)
                else:
                    durations[method_name].append(t_hit)
                    events[method_name].append(1)

    # Build survival curves
    survival: Dict[str, Dict[str, np.ndarray]] = {}
    time_points = np.arange(0, horizon + 1)

    for method_name in TARGET_METHODS:
        durs = np.array(durations[method_name], dtype=int)
        evts = np.array(events[method_name], dtype=int)
        if durs.size == 0:
            continue

        S = np.ones_like(time_points, dtype=float)
        at_risk = durs.size
        S_val = 1.0

        for t in range(1, horizon + 1):
            # Events at this time
            events_t = np.sum((durs == t) & (evts == 1))
            # At risk at this time
            if t == 1:
                at_risk_t = at_risk
            else:
                # Those with duration >= t
                at_risk_t = np.sum(durs >= t)
            if at_risk_t > 0:
                S_val *= (1.0 - events_t / at_risk_t)
            S[t] = S_val

        survival[method_name] = {
            "time": time_points,
            "survival": S,
        }

    return survival


def plot_leadtime_km(survival: Dict[str, Dict[str, np.ndarray]]):
    """Create leadtime_km.png from survival curves."""
    fig, ax = plt.subplots(figsize=(4, 3))

    for method_name in TARGET_METHODS:
        if method_name not in survival:
            continue
        t = survival[method_name]["time"]
        S = survival[method_name]["survival"]
        ax.step(
            t,
            S,
            where="post",
            label=METHOD_LABELS[method_name],
            color=METHOD_COLORS[method_name],
        )

    ax.set_xlabel("Years from detection")
    ax.set_ylabel("Survival (not yet integrated)")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(range(0, 7))
    ax.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    out_path = FIG_DIR / "leadtime_km.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved lead-time KM figure to {out_path}")


def main():
    data = load_multi_window_results()

    # Detection-time evidence distributions
    metrics = collect_detection_evidence()
    plot_detection_evidence(metrics)

    # Lead-time survival curves
    survival = compute_leadtime_survival(data, horizon=6, integration_threshold=5)
    plot_leadtime_km(survival)


if __name__ == "__main__":
    main()


