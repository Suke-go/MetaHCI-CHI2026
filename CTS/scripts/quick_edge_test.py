"""Quick test of edge-support bootstrap on V_year concepts."""

import numpy as np
from gensim.models import Word2Vec
from src.phase3_topology.vocabulary import build_year_vocab
from src.phase3_topology.edge_bootstrap import run_edge_support_bootstrap

# Build V_year
V_year, df, _ = build_year_vocab(2024, min_df=3)
print(f"V_2024: {len(V_year)} concepts")

# Load model
model = Word2Vec.load("models/slices/2024.model")

# Filter to words in model
valid = [w for w in V_year if w in model.wv]
print(f"In model: {len(valid)}")

# Take top 50 by df
top_50 = sorted(valid, key=lambda w: -df.get(w, 0))[:50]
print(f"Top 50 by df: {top_50[:10]}...")

# Compute distance matrix
vectors = np.array([model.wv[w] for w in top_50])
norms = np.linalg.norm(vectors, axis=1, keepdims=True)
vectors_norm = vectors / (norms + 1e-10)
cos_sim = np.dot(vectors_norm, vectors_norm.T)
cos_sim = np.clip(cos_sim, -1.0, 1.0)
dist_matrix = np.arccos(cos_sim) / np.pi

# Run bootstrap
result = run_edge_support_bootstrap(
    top_50, dist_matrix,
    n_bootstrap=50,
    support_threshold=0.20,
    top_k_edges=15,
)

print(f"\nH1 Complexity: {result['h1_complexity']['mean']:.4f}")
print(f"Stable Edges: {result['n_stable_edges']}")
print("\nTop 10 Edges:")
for edge in list(result.get("stable_edges", []))[:10]:
    s = result.get("edge_support", {}).get(edge, 0)
    print(f"  {edge}: {s:.3f}")
