"""
UMAP + kNN network visualization for one year (minimal colors).

What it makes
-------------
A single figure where concepts (words) are laid out in 2D using UMAP applied to
Word2Vec embeddings for a given year, with a sparse kNN network overlaid.
The goal is an intuitive "map" of conceptual relations, not a colorful dashboard.

Inputs (existing in repo)
-------------------------
- models/slices/{YEAR}.model  (Gensim Word2Vec)

Outputs (default)
-----------------
- results/figures/umap_network_{YEAR}.png

Usage
-----
python TDA/CTS/scripts/visualize_umap_network.py --year 2024
python TDA/CTS/scripts/visualize_umap_network.py --year 2018 --n-words 400 --k 12 --label-count 25

Notes
-----
- Colors are grayscale only.
- Labels are limited (top by degree) to avoid clutter; override with --label-words.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError as e:  # pragma: no cover
    raise SystemExit("matplotlib is required (install optional notebook deps).") from e

try:
    import networkx as nx
except ImportError as e:  # pragma: no cover
    raise SystemExit("networkx is required.") from e

try:
    # Reuse the same cleaning/layering used in analysis (phase3_topology)
    from src.phase3_topology.terms_cleaning import canonicalize_term, is_concept
    from src.phase3_topology.vocabulary import build_year_vocab
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "Failed to import analysis vocabulary/cleaning (src.phase3_topology). "
        "Run this from the TDA/CTS project root via `uv run ...`."
    ) from e

from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform

try:
    import umap  # umap-learn
except Exception as e:  # pragma: no cover
    raise SystemExit("umap-learn is required. Install it (see pyproject.toml optional deps).") from e


PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "slices"
OUT_DIR_DEFAULT = PROJECT_ROOT / "results" / "figures"

# Match the analysis canonical term contract: ^[a-z0-9]+([_-][a-z0-9]+)*$
TOKEN_OK_RE = re.compile(r"^[a-z0-9]+([_-][a-z0-9]+)*$", re.IGNORECASE)

# Extra exclusions for *visualization labels* (beyond analysis cleaning).
# This is intentionally a small set; keep it focused on non-concept discourse artifacts.
DISALLOWED_TERMS = {
    # User-requested: remove these from labels (and from concept list if encountered)
    "current",
    "discuss",
    "systems",
    "system",
    "improved",
    "issue",
    "issues",
    "making",
    "make",
    "questions",
    "question",
    "particular",
    "temporal",
}


def load_model(year: int) -> Word2Vec:
    path = MODELS_DIR / f"{year}.model"
    if not path.exists():
        raise FileNotFoundError(f"Missing model: {path}")
    return Word2Vec.load(str(path))


def top_vocab(model: Word2Vec, n_words: int) -> List[str]:
    items = []
    for w in model.wv.key_to_index:
        try:
            c = int(model.wv.get_vecattr(w, "count"))
        except Exception:
            c = 0
        items.append((w, c))
    items.sort(key=lambda x: x[1], reverse=True)
    return [w for w, _ in items[:n_words]]


def _term_vector(term: str, model: Word2Vec) -> Optional[np.ndarray]:
    """
    Return a normalized vector for a (possibly multi-token) canonical term.

    - If term exists in the model vocabulary, use it directly.
    - Otherwise, approximate by averaging vectors of its parts split by '_' / '-'.
      Parts are canonicalized and filtered through the same concept rules.
    """
    if term in model.wv:
        v = np.array(model.wv[term], dtype=np.float32)
    else:
        parts = re.split(r"[_-]+", term)
        vecs = []
        for p in parts:
            if not p:
                continue
            cp = canonicalize_term(p)
            if cp is None:
                continue
            if not is_concept(cp):
                continue
            if cp in DISALLOWED_TERMS:
                continue
            if cp in model.wv:
                vecs.append(np.array(model.wv[cp], dtype=np.float32))
        if not vecs:
            return None
        v = np.mean(np.stack(vecs, axis=0), axis=0)

    n = float(np.linalg.norm(v))
    if n <= 0:
        return None
    return v / n


def token_ok(w: str) -> bool:
    # Apply the same canonicalization/layer filtering used in analysis.
    t = canonicalize_term(w)
    if t is None:
        return False
    if not TOKEN_OK_RE.match(t):
        return False
    if not is_concept(t):
        return False
    if t in DISALLOWED_TERMS:
        return False
    return True


def vectors_for_words(model: Word2Vec, words: Sequence[str]) -> np.ndarray:
    vecs = np.array([model.wv[w] for w in words], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def cosine_dist_matrix(vecs_normed: np.ndarray) -> np.ndarray:
    d = pdist(vecs_normed, metric="cosine")
    return squareform(d)


def build_knn_graph(words: Sequence[str], dist: np.ndarray, k: int) -> nx.Graph:
    n = len(words)
    G = nx.Graph()
    for w in words:
        G.add_node(w)
    for i in range(n):
        row = dist[i].copy()
        row[i] = np.inf
        nn = np.argsort(row)[:k]
        for j in nn:
            if not np.isfinite(row[j]):
                continue
            u, v = words[i], words[j]
            if u == v:
                continue
            wgt = float(row[j])
            if G.has_edge(u, v):
                if wgt < G[u][v].get("weight", math.inf):
                    G[u][v]["weight"] = wgt
            else:
                G.add_edge(u, v, weight=wgt)
    return G


def pick_labels(
    words: Sequence[str],
    coords: np.ndarray,
    G: nx.Graph,
    label_count: int,
    label_words: Optional[List[str]] = None,
    *,
    strategy: str = "spread",
    candidate_pool: int = 300,
) -> List[str]:
    if label_words:
        return [w for w in label_words if w in G]

    # Build candidate pool: high-degree content words
    idx = {w: i for i, w in enumerate(words)}
    deg_sorted = sorted(G.degree, key=lambda x: x[1], reverse=True)
    candidates: list[tuple[str, int]] = []
    for w, d in deg_sorted:
        if w not in idx:
            continue
        if token_ok(w):
            candidates.append((w, int(d)))
        if len(candidates) >= candidate_pool:
            break

    if not candidates:
        return []

    if strategy == "degree":
        return [w for w, _ in candidates[:label_count]]

    # Spread strategy: greedy farthest-point sampling in UMAP space, seeded by degree.
    selected: list[str] = [candidates[0][0]]
    selected_set = {selected[0]}

    cand_words = [w for w, _ in candidates]
    cand_degs = np.array([d for _, d in candidates], dtype=np.float32)
    cand_xy = np.array([coords[idx[w]] for w in cand_words], dtype=np.float32)

    # Degree weight (keep subtle; primary objective is spatial spread)
    if cand_degs.max() > 0:
        deg_w = np.log1p(cand_degs) / np.log1p(cand_degs.max())
    else:
        deg_w = np.zeros_like(cand_degs)

    sel_xy = [cand_xy[0]]
    while len(selected) < min(label_count, len(cand_words)):
        sel_mat = np.stack(sel_xy, axis=0)  # (m,2)
        # Compute distance to nearest selected label
        # (n,m,2) -> (n,m)
        d2 = ((cand_xy[:, None, :] - sel_mat[None, :, :]) ** 2).sum(axis=2)
        min_d = np.sqrt(np.minimum.reduce(d2, axis=1))

        # Penalize already-selected
        for i, w in enumerate(cand_words):
            if w in selected_set:
                min_d[i] = -1.0

        score = min_d + 0.10 * deg_w  # small nudge toward higher-degree words
        best_i = int(np.argmax(score))
        best_w = cand_words[best_i]
        if best_w in selected_set:
            break
        selected.append(best_w)
        selected_set.add(best_w)
        sel_xy.append(cand_xy[best_i])

    return selected


def plot_umap_network(
    year: int,
    words: Sequence[str],
    coords: np.ndarray,
    G: nx.Graph,
    label_words: Sequence[str],
    out_path: Path,
    title: Optional[str] = None,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 7.5))

    pos = {w: coords[i] for i, w in enumerate(words)}

    # edges: very light gray
    for u, v in G.edges():
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        ax.plot([x1, x2], [y1, y2], color="0.2", alpha=0.06, linewidth=0.7, zorder=1)

    # nodes: dark gray
    node_xy = coords
    ax.scatter(node_xy[:, 0], node_xy[:, 1], s=10, color="0.15", alpha=0.85, zorder=2)

    # labels: slightly larger points + text
    for w in label_words:
        x, y = pos[w]
        ax.scatter([x], [y], s=26, color="0.05", alpha=0.95, zorder=3)
        ax.text(x, y, w, fontsize=10, color="0.05", zorder=4)

    ax.set_axis_off()
    # Title intentionally omitted by default (for paper figures). Enable via --title if needed.
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.text(
        0.01,
        0.01,
        f"N={len(words)} concepts, k={int(np.mean([d for _, d in G.degree()]))} avg degree≈{np.mean([d for _, d in G.degree()]):.1f}",
        transform=ax.transAxes,
        fontsize=10,
        color="0.35",
        ha="left",
        va="bottom",
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--year", type=int, required=True)
    p.add_argument(
        "--vocab-source",
        type=str,
        default="analysis",
        choices=["analysis", "model"],
        help="Which vocabulary to visualize (default: analysis year-closed concepts).",
    )
    p.add_argument(
        "--year-data-dir",
        type=str,
        default="data/raw/by_year",
        help="Directory containing per-year JSONL (used when vocab-source=analysis).",
    )
    p.add_argument(
        "--min-df",
        type=int,
        default=None,
        help="Min document frequency for year-closed vocab (default: analysis adaptive).",
    )
    p.add_argument("--n-words", type=int, default=500)
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--label-count", type=int, default=30)
    p.add_argument("--label-words", type=str, default=None, help="Comma-separated explicit labels")
    p.add_argument(
        "--label-strategy",
        type=str,
        default="spread",
        choices=["spread", "degree"],
        help="How to choose labels (default: spread across the map).",
    )
    p.add_argument("--label-candidate-pool", type=int, default=300, help="Candidate pool size for label selection")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-dist", type=float, default=0.25)
    p.add_argument("--n-neighbors", type=int, default=20, help="UMAP neighborhood size")
    p.add_argument("--title", type=str, default=None, help="Optional figure title (default: none)")
    p.add_argument("--out", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    model = load_model(args.year)
    # ------------------------------------------------------------
    # 1) Choose the vocabulary to visualize (prefer analysis concepts)
    # ------------------------------------------------------------
    candidate_terms: List[str] = []
    if args.vocab_source == "analysis":
        year_dir = Path(args.year_data_dir)
        V_year, df_counts, _ = build_year_vocab(args.year, min_df=args.min_df, data_dir=year_dir)
        # Sort by document frequency (desc); only keep terms in V_year
        sorted_terms = [t for t, _ in sorted(df_counts.items(), key=lambda x: -x[1]) if t in V_year]
        candidate_terms = [t for t in sorted_terms if token_ok(t) and t not in DISALLOWED_TERMS]
    else:
        raw_words = top_vocab(model, args.n_words * 3)  # oversample then filter
        candidate_terms = [w for w in raw_words if token_ok(w)]

    # ------------------------------------------------------------
    # 2) Build vectors for terms (with phrase fallback)
    # ------------------------------------------------------------
    words: List[str] = []
    vec_list: List[np.ndarray] = []
    for t in candidate_terms:
        v = _term_vector(t, model)
        if v is None:
            continue
        words.append(t)
        vec_list.append(v)
        if len(words) >= int(args.n_words):
            break

    if len(words) < 50:
        raise SystemExit(f"Too few usable concepts after filtering/embedding: {len(words)}")

    vecs = np.stack(vec_list, axis=0)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=int(args.n_neighbors),
        min_dist=float(args.min_dist),
        metric="cosine",
        random_state=int(args.seed),
    )
    coords = reducer.fit_transform(vecs)

    dist = cosine_dist_matrix(vecs)
    G = build_knn_graph(words, dist, k=int(args.k))

    label_words = None
    if args.label_words:
        label_words = [w.strip() for w in args.label_words.split(",") if w.strip()]
    labels = pick_labels(
        words,
        coords=coords,
        G=G,
        label_count=int(args.label_count),
        label_words=label_words,
        strategy=str(args.label_strategy),
        candidate_pool=int(args.label_candidate_pool),
    )

    out_path = Path(args.out) if args.out else (OUT_DIR_DEFAULT / f"umap_network_{args.year}.png")
    plot_umap_network(
        year=args.year,
        words=words,
        coords=coords,
        G=G,
        label_words=labels,
        out_path=out_path,
        title=args.title,
    )


