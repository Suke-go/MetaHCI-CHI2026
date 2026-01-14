"""
Generate teaser panels (A–F) as PNGs from existing CTS artifacts.

Goal
----
Create six editable PNG panels for the CHI EA teaser that are based on the
real corpus/models/results in this repo (not the old hand-made teaser.pdf).

Inputs (existing in repo)
-------------------------
- results/tda_baseline_comparison.json   (top_h1_edges + base_year/future_year)
- models/slices/{YEAR}.model            (Word2Vec)
- data/corpus/{YEAR}.txt                (co-occurrence by year)

Outputs
-------
figures/teaser_panels/teaser_A.png ... teaser_F.png

Usage
-----
python TDA/CTS/scripts/generate_teaser_panels.py --out TDA/CTS/figures/teaser_panels

Notes
-----
- We try to choose a “hard” bridge-like pair (c<=t=0 and CN=0) from top_h1_edges.
- Louvain clustering is optional (python-louvain). If unavailable, we fall back to
  greedy modularity communities on the local subgraph.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
except ImportError as e:  # pragma: no cover
    raise SystemExit("matplotlib is required. Install optional deps (see pyproject.toml).") from e

try:
    import networkx as nx
except ImportError as e:  # pragma: no cover
    raise SystemExit("networkx is required. Install deps (see pyproject.toml).") from e

try:
    import community as community_louvain  # python-louvain
    LOUVAIN_AVAILABLE = True
except Exception:
    community_louvain = None
    LOUVAIN_AVAILABLE = False

from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform


PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "tda_baseline_comparison.json"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models" / "slices"
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"


TOKEN_OK_RE = re.compile(r"^[a-z0-9][a-z0-9\-]*[a-z0-9]$", re.IGNORECASE)
PUNCT_RE = re.compile(r"[.,;:(){}\[\]\"'`]")


def _clean_token(tok: str) -> str:
    return tok.strip().lower().strip(".,;:()[]{}\"'`")


def _token_is_reasonable(tok: str) -> bool:
    t = _clean_token(tok)
    if len(t) < 3:
        return False
    if PUNCT_RE.search(t):
        return False
    if not TOKEN_OK_RE.match(t):
        return False
    # avoid obvious stopword-ish artifacts from earlier pipelines
    if t in {"are", "is", "was", "were", "the", "and", "for", "with", "that", "this", "from"}:
        return False
    return True


@dataclass(frozen=True)
class TeaserPair:
    w1: str
    w2: str
    persistence: float
    cooc_cum_at_base: int
    cooc_at_base_year: int
    cn_at_base: int


def load_w2v_model(models_dir: Path, year: int) -> Word2Vec:
    path = models_dir / f"{year}.model"
    if not path.exists():
        raise FileNotFoundError(f"Word2Vec model not found: {path}")
    return Word2Vec.load(str(path))


def select_top_vocab(model: Word2Vec, n_words: int) -> List[str]:
    # Sort by count desc
    words_counts = []
    for w in model.wv.key_to_index:
        try:
            c = int(model.wv.get_vecattr(w, "count"))
        except Exception:
            c = 0
        words_counts.append((w, c))
    words_counts.sort(key=lambda x: x[1], reverse=True)
    words = [w for w, _ in words_counts[:n_words]]
    return words


def compute_distance_matrix(words: Sequence[str], model: Word2Vec) -> np.ndarray:
    vectors = np.array([model.wv[w] for w in words], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = vectors / norms
    dists = pdist(normalized, metric="cosine")
    return squareform(dists)


def build_knn_graph(dist_matrix: np.ndarray, words: Sequence[str], k: int) -> nx.Graph:
    n = len(words)
    G = nx.Graph()
    for w in words:
        G.add_node(w)
    for i in range(n):
        row = dist_matrix[i].copy()
        row[i] = np.inf
        nn_idx = np.argsort(row)[:k]
        for j in nn_idx:
            if not np.isfinite(row[j]):
                continue
            u, v = words[i], words[j]
            if u == v:
                continue
            d = float(dist_matrix[i, j])
            if G.has_edge(u, v):
                if d < G[u][v].get("weight", math.inf):
                    G[u][v]["weight"] = d
            else:
                G.add_edge(u, v, weight=d)
    return G


def cooccurrence_for_pair_in_year(corpus_dir: Path, year: int, w1: str, w2: str) -> int:
    """
    Count number of documents (lines) in corpus YEAR.txt where both tokens appear.
    This is lightweight and only checks a single pair.
    """
    p = corpus_dir / f"{year}.txt"
    if not p.exists():
        return 0
    w1c, w2c = _clean_token(w1), _clean_token(w2)
    if w1c == w2c:
        return 0
    count = 0
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip().lower()
            if not text:
                continue
            tokens = {_clean_token(t) for t in text.split()}
            if w1c in tokens and w2c in tokens:
                count += 1
    return count


def cooccurrence_by_year(corpus_dir: Path, start_year: int, end_year: int, w1: str, w2: str) -> Dict[int, int]:
    return {y: cooccurrence_for_pair_in_year(corpus_dir, y, w1, w2) for y in range(start_year, end_year + 1)}


def cumulative_cooccurrence_up_to(corpus_dir: Path, start_year: int, year: int, w1: str, w2: str) -> int:
    return sum(cooccurrence_for_pair_in_year(corpus_dir, y, w1, w2) for y in range(start_year, year + 1))


def common_neighbors_count(G: nx.Graph, w1: str, w2: str) -> int:
    if w1 not in G or w2 not in G:
        return 0
    try:
        return len(set(G.neighbors(w1)) & set(G.neighbors(w2)))
    except Exception:
        return 0


def shortest_explanation_path(G: nx.Graph, w1: str, w2: str, max_intermediates: int = 6) -> List[str]:
    if w1 not in G or w2 not in G:
        return [w1, w2]
    H = G.copy()
    if H.has_edge(w1, w2):
        H.remove_edge(w1, w2)
    try:
        path = nx.shortest_path(H, source=w1, target=w2, weight="weight")
    except Exception:
        return [w1, w2]
    if len(path) <= 2:
        return path
    mids = path[1:-1]
    if len(mids) > max_intermediates:
        mids = mids[:max_intermediates]
    return [path[0], *mids, path[-1]]


def first_year_reaching_threshold(series: Dict[int, int], threshold: int) -> Optional[int]:
    for y in sorted(series.keys()):
        if series[y] >= threshold:
            return y
    return None


def _pick_hard_h1_pair(
    top_h1_edges: Sequence[dict],
    G_knn: nx.Graph,
    corpus_dir: Path,
    base_year: int,
    corpus_start_year: int,
) -> TeaserPair:
    """
    Choose an edge that is:
    - token-clean
    - cooc at base_year == 0
    - CN in kNN graph == 0
    falling back progressively if strict conditions fail.
    """
    candidates: List[Tuple[str, str, float]] = []
    for item in top_h1_edges:
        edge = item.get("edge", [])
        if not isinstance(edge, list) or len(edge) != 2:
            continue
        a, b = edge[0], edge[1]
        if not (_token_is_reasonable(a) and _token_is_reasonable(b)):
            continue
        a, b = _clean_token(a), _clean_token(b)
        if a == b:
            continue
        pers = float(item.get("persistence", 0.0))
        candidates.append((a, b, pers))

    if not candidates:
        raise RuntimeError("No reasonable top_h1_edges candidates after filtering.")

    # Try strict: cumulative cooc<=t == 0 and CN==0
    for a, b, pers in candidates:
        cooc_year = cooccurrence_for_pair_in_year(corpus_dir, base_year, a, b)
        cooc_cum = cumulative_cooccurrence_up_to(corpus_dir, corpus_start_year, base_year, a, b)
        cn = common_neighbors_count(G_knn, a, b)
        if cooc_cum == 0 and cn == 0:
            return TeaserPair(a, b, pers, cooc_cum, cooc_year, cn)

    # Relax CN
    for a, b, pers in candidates:
        cooc_year = cooccurrence_for_pair_in_year(corpus_dir, base_year, a, b)
        cooc_cum = cumulative_cooccurrence_up_to(corpus_dir, corpus_start_year, base_year, a, b)
        cn = common_neighbors_count(G_knn, a, b)
        if cooc_cum == 0:
            return TeaserPair(a, b, pers, cooc_cum, cooc_year, cn)

    # Last resort: take top candidate
    a, b, pers = candidates[0]
    cooc_year = cooccurrence_for_pair_in_year(corpus_dir, base_year, a, b)
    cooc_cum = cumulative_cooccurrence_up_to(corpus_dir, corpus_start_year, base_year, a, b)
    cn = common_neighbors_count(G_knn, a, b)
    return TeaserPair(a, b, pers, cooc_cum, cooc_year, cn)


def _community_labels_local(subG: nx.Graph) -> Dict[str, int]:
    if subG.number_of_nodes() == 0:
        return {}
    if LOUVAIN_AVAILABLE:
        # python-louvain expects positive weights; convert distance to similarity.
        H = subG.copy()
        for u, v, d in H.edges(data=True):
            dist = float(d.get("weight", 1.0))
            H[u][v]["weight"] = 1.0 / (1e-6 + dist)
        part = community_louvain.best_partition(H, weight="weight", random_state=42)
        return {str(k): int(v) for k, v in part.items()}

    # fallback: greedy modularity communities (on similarity weights)
    H = subG.copy()
    for u, v, d in H.edges(data=True):
        dist = float(d.get("weight", 1.0))
        H[u][v]["weight"] = 1.0 / (1e-6 + dist)
    comms = list(nx.algorithms.community.greedy_modularity_communities(H, weight="weight"))
    labels: Dict[str, int] = {}
    for i, c in enumerate(comms):
        for node in c:
            labels[str(node)] = i
    return labels


def _draw_network_panel(
    ax,
    subG: nx.Graph,
    pos: Dict[str, np.ndarray],
    focal_nodes: Sequence[str],
    highlight_path: Optional[List[str]] = None,
    highlight_edge: Optional[Tuple[str, str]] = None,
    title: str = "",
    subtitle: str = "",
):
    labels = _community_labels_local(subG)
    if labels:
        comm_ids = sorted(set(labels.values()))
        palette = plt.get_cmap("tab10")
        node_colors = [palette(labels.get(n, 0) % 10) for n in subG.nodes()]
    else:
        node_colors = "0.6"

    # Base edges
    nx.draw_networkx_edges(subG, pos, ax=ax, width=0.8, alpha=0.35, edge_color="0.4")
    # Nodes
    nx.draw_networkx_nodes(subG, pos, ax=ax, node_size=220, node_color=node_colors, linewidths=0.6, edgecolors="0.15")

    # Label focal nodes + (optionally) path nodes
    focus_set = set(focal_nodes)
    if highlight_path:
        focus_set |= set(highlight_path)
    label_map = {n: n for n in subG.nodes() if n in focus_set}
    nx.draw_networkx_labels(subG, pos, labels=label_map, ax=ax, font_size=9, font_color="black")

    # Highlight explanation path
    if highlight_path and len(highlight_path) >= 2:
        path_edges = list(zip(highlight_path[:-1], highlight_path[1:]))
        nx.draw_networkx_edges(subG, pos, edgelist=path_edges, ax=ax, width=2.4, edge_color="0.05", alpha=0.9)

    # Highlight bridge edge
    if highlight_edge:
        u, v = highlight_edge
        if subG.has_node(u) and subG.has_node(v):
            # draw as straight segment regardless of whether present in subG
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            ax.plot([x1, x2], [y1, y2], color="#cc0000", linewidth=3.2, alpha=0.95)

    # Focal nodes styling on top
    for fn in focal_nodes:
        if fn in subG:
            x, y = pos[fn]
            ax.scatter([x], [y], s=420, facecolors="none", edgecolors="#cc0000", linewidths=2.0, zorder=5)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=16)
    if subtitle:
        ax.text(0.5, 1.00, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color="0.25")
    ax.axis("off")


def _subgraph_around_pair(G: nx.Graph, w1: str, w2: str, radius: int = 2, max_nodes: int = 60) -> nx.Graph:
    eg1 = nx.ego_graph(G, w1, radius=radius)
    eg2 = nx.ego_graph(G, w2, radius=radius)
    sub = nx.compose(eg1, eg2)
    if sub.number_of_nodes() <= max_nodes:
        return sub
    # keep highest-degree nodes + endpoints
    deg = sorted(sub.degree, key=lambda x: x[1], reverse=True)
    keep = {w1, w2}
    for n, _ in deg:
        keep.add(n)
        if len(keep) >= max_nodes:
            break
    return sub.subgraph(list(keep)).copy()


def _pick_baseline_near_closure_pair(G: nx.Graph, sample_nodes: int = 180, tries_per_node: int = 20) -> Tuple[str, str, int]:
    """
    Find two nodes with many shared neighbors (CN high) to represent near-closure.
    We search among non-edges in the kNN graph.
    """
    rng = np.random.default_rng(42)
    nodes = list(G.nodes())
    if len(nodes) < 10:
        raise RuntimeError("kNN graph too small to select baseline pair.")
    sampled = rng.choice(nodes, size=min(sample_nodes, len(nodes)), replace=False).tolist()
    best = ("", "", -1)
    for u in sampled:
        nu = list(G.neighbors(u))
        if len(nu) < 5:
            continue
        candidates = rng.choice(nu, size=min(tries_per_node, len(nu)), replace=False).tolist()
        for v in candidates:
            if u == v:
                continue
            # we want a missing edge to mirror link-prediction setting
            if G.has_edge(u, v):
                continue
            cn = common_neighbors_count(G, u, v)
            if cn > best[2]:
                best = (u, v, cn)
    if best[2] < 0:
        # fallback: just pick two nodes far apart in degree
        nodes_sorted = sorted(G.degree, key=lambda x: x[1], reverse=True)
        return nodes_sorted[0][0], nodes_sorted[-1][0], common_neighbors_count(G, nodes_sorted[0][0], nodes_sorted[-1][0])
    return best


def _save(fig, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def make_panel_A(G_knn: nx.Graph, out_path: Path):
    u, v, cn = _pick_baseline_near_closure_pair(G_knn)
    sub = _subgraph_around_pair(G_knn, u, v, radius=2, max_nodes=70)
    pos = nx.spring_layout(sub, seed=2, k=0.65)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    _draw_network_panel(
        ax,
        sub,
        pos,
        focal_nodes=[u, v],
        title="(A) Baseline: near-closure",
        subtitle=f"Many shared neighbors (CN={cn})",
    )
    _save(fig, out_path)


def make_panel_B(G_knn: nx.Graph, pair: TeaserPair, base_year: int, out_path: Path):
    sub = _subgraph_around_pair(G_knn, pair.w1, pair.w2, radius=2, max_nodes=70)
    pos = nx.spring_layout(sub, seed=3, k=0.65)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    _draw_network_panel(
        ax,
        sub,
        pos,
        focal_nodes=[pair.w1, pair.w2],
        title="(B) Our target: low-evidence pair",
        subtitle=f"c≤t≈0 (cum={pair.cooc_cum_at_base}), cooc@{base_year}={pair.cooc_at_base_year}, CN={pair.cn_at_base}",
    )
    _save(fig, out_path)


def make_panel_C(G_knn: nx.Graph, pair: TeaserPair, path: List[str], out_path: Path):
    sub = _subgraph_around_pair(G_knn, pair.w1, pair.w2, radius=2, max_nodes=70)
    pos = nx.spring_layout(sub, seed=4, k=0.65)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    _draw_network_panel(
        ax,
        sub,
        pos,
        focal_nodes=[pair.w1, pair.w2],
        highlight_path=path,
        title="(C) Topology appears",
        subtitle="Shortest explanation path traces a loop candidate",
    )
    _save(fig, out_path)


def make_panel_D(G_knn: nx.Graph, pair: TeaserPair, path: List[str], out_path: Path):
    sub = _subgraph_around_pair(G_knn, pair.w1, pair.w2, radius=2, max_nodes=70)
    pos = nx.spring_layout(sub, seed=5, k=0.65)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    _draw_network_panel(
        ax,
        sub,
        pos,
        focal_nodes=[pair.w1, pair.w2],
        highlight_path=path,
        highlight_edge=(pair.w1, pair.w2),
        title="(D) Bridge extraction",
        subtitle="Bridge edge highlighted on the representative cycle",
    )
    _save(fig, out_path)


def make_panel_E(pair: TeaserPair, path: List[str], dist: Optional[float], base_year: int, out_path: Path):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.axis("off")

    title = "(E) Auditable output card"
    ax.text(0.02, 0.95, title, fontsize=12, fontweight="bold", transform=ax.transAxes, va="top")

    card = mpatches.FancyBboxPatch(
        (0.05, 0.15),
        0.90,
        0.72,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor="#f3f3f3",
        edgecolor="0.75",
        linewidth=1.0,
        transform=ax.transAxes,
    )
    ax.add_patch(card)

    ax.text(0.09, 0.80, f"Bridge pair: {pair.w1} — {pair.w2}", fontsize=12, fontweight="bold", transform=ax.transAxes)
    ax.text(0.09, 0.72, f"Evidence at detection (t={base_year}):", fontsize=10.5, fontweight="bold", transform=ax.transAxes)
    ax.text(
        0.12,
        0.65,
        f"c≤t (cumulative) = {pair.cooc_cum_at_base}",
        fontsize=9.6,
        transform=ax.transAxes,
    )
    ax.text(
        0.12,
        0.59,
        f"co-occurrence@t = {pair.cooc_at_base_year}   |   common neighbors (kNN) = {pair.cn_at_base}",
        fontsize=9.6,
        transform=ax.transAxes,
    )
    if dist is not None:
        ax.text(0.12, 0.53, f"embedding cosine distance = {dist:.3f}", fontsize=9.6, transform=ax.transAxes)

    ax.text(0.09, 0.44, "Explanation (representative path):", fontsize=10.5, fontweight="bold", transform=ax.transAxes)
    ax.text(0.12, 0.38, " → ".join(path), fontsize=9.4, transform=ax.transAxes)
    ax.text(0.09, 0.22, f"Topological signal: persistence ≈ {pair.persistence:.3f}", fontsize=9.4, transform=ax.transAxes, color="0.25")

    _save(fig, out_path)


def make_panel_F(pair: TeaserPair, series: Dict[int, int], base_year: int, theta: int, out_path: Path):
    years = sorted(series.keys())
    vals = [series[y] for y in years]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(years, vals, marker="o", linewidth=2, markersize=4.5, color="#2E86AB")
    ax.axvline(base_year, color="#cc0000", linestyle="--", linewidth=1.8, alpha=0.8, label=f"Detected (t={base_year})")
    ax.axhline(theta, color="0.2", linestyle=":", linewidth=1.5, alpha=0.9, label=f"Integration threshold θ={theta}")

    first = first_year_reaching_threshold(series, theta)
    if first is not None:
        ax.scatter([first], [series[first]], s=60, color="#2ca02c", zorder=5, label=f"First ≥θ ({first})")

    ax.set_title("(F) Temporal realization", fontsize=12, fontweight="bold", pad=6)
    ax.set_xlabel("Year")
    ax.set_ylabel("Co-occurrence count")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.text(0.02, 0.03, f"Pair: {pair.w1}—{pair.w2}", transform=ax.transAxes, fontsize=9, color="0.25")
    _save(fig, out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=str, default=str(DEFAULT_RESULTS), help="Path to tda_baseline_comparison.json")
    p.add_argument("--models-dir", type=str, default=str(DEFAULT_MODELS_DIR), help="Directory containing slices/*.model")
    p.add_argument("--corpus-dir", type=str, default=str(DEFAULT_CORPUS_DIR), help="Directory containing corpus YEAR.txt files")
    p.add_argument("--base-year", type=int, default=None, help="Override base_year (detection time)")
    p.add_argument("--future-year", type=int, default=None, help="Override future_year (end time for panel F)")
    p.add_argument("--n-words", type=int, default=None, help="Override vocab size (default from results file)")
    p.add_argument("--k", type=int, default=15, help="k for kNN graph")
    p.add_argument("--theta", type=int, default=5, help="integration threshold for panel F")
    p.add_argument("--pair", type=str, default=None, help="Override pair as 'word1,word2'")
    p.add_argument("--out", type=str, default=str(PROJECT_ROOT / "figures" / "teaser_panels"), help="Output directory")
    p.add_argument("--corpus-start-year", type=int, default=1999, help="Start year for cumulative c<=t evidence")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    results_path = Path(args.results)
    models_dir = Path(args.models_dir)
    corpus_dir = Path(args.corpus_dir)
    out_dir = Path(args.out)

    data = json.loads(results_path.read_text(encoding="utf-8"))
    base_year = int(args.base_year or data["base_year"])
    future_year = int(args.future_year or data["future_year"])
    n_words = int(args.n_words or data.get("n_words", 500))
    top_h1_edges = data.get("top_h1_edges", [])

    model = load_w2v_model(models_dir, base_year)
    words = select_top_vocab(model, n_words)

    # Ensure candidate pair endpoints exist in words list (we'll also allow override)
    dist_matrix = compute_distance_matrix(words, model)
    G_knn = build_knn_graph(dist_matrix, words, k=int(args.k))

    if args.pair:
        parts = [p.strip() for p in args.pair.split(",")]
        if len(parts) != 2:
            raise SystemExit("--pair must be 'word1,word2'")
        w1, w2 = _clean_token(parts[0]), _clean_token(parts[1])
        pers = 0.0
        cooc_year = cooccurrence_for_pair_in_year(corpus_dir, base_year, w1, w2)
        cooc_cum = cumulative_cooccurrence_up_to(corpus_dir, int(args.corpus_start_year), base_year, w1, w2)
        cn = common_neighbors_count(G_knn, w1, w2)
        pair = TeaserPair(w1, w2, pers, cooc_cum, cooc_year, cn)
    else:
        pair = _pick_hard_h1_pair(
            top_h1_edges,
            G_knn,
            corpus_dir,
            base_year,
            corpus_start_year=int(args.corpus_start_year),
        )

    # Explanation path and distance
    path = shortest_explanation_path(G_knn, pair.w1, pair.w2, max_intermediates=6)
    dist = None
    if pair.w1 in words and pair.w2 in words:
        i = words.index(pair.w1)
        j = words.index(pair.w2)
        dist = float(dist_matrix[i, j])

    # Co-occurrence series for (F)
    series = cooccurrence_by_year(corpus_dir, base_year, future_year, pair.w1, pair.w2)

    # Panels
    make_panel_A(G_knn, out_dir / "teaser_A.png")
    make_panel_B(G_knn, pair, base_year, out_dir / "teaser_B.png")
    make_panel_C(G_knn, pair, path, out_dir / "teaser_C.png")
    make_panel_D(G_knn, pair, path, out_dir / "teaser_D.png")
    make_panel_E(pair, path, dist, base_year, out_dir / "teaser_E.png")
    make_panel_F(pair, series, base_year, int(args.theta), out_dir / "teaser_F.png")


