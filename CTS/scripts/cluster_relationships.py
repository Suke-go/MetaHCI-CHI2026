"""Analyze semantic relationships between clusters using Word2Vec similarity."""

import json
import numpy as np
from pathlib import Path
from gensim.models import Word2Vec

# Load compass model for cross-cluster analysis
print("Loading compass model...")
model = Word2Vec.load("models/compass.model")

# Load clusters
with open('results/topology/topic_clusters_data_driven.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

clusters = data['clusters']

# Compute cluster centroids
print("\nComputing cluster centroids...")
centroids = {}
for name, info in clusters.items():
    words = info['words']
    vectors = [model.wv[w] for w in words if w in model.wv]
    if vectors:
        centroids[name] = np.mean(vectors, axis=0)

# Compute pairwise similarity between clusters
print("\n" + "="*70)
print("INTER-CLUSTER SIMILARITY MATRIX (Cosine Similarity)")
print("="*70)

cluster_names = sorted(centroids.keys())
n = len(cluster_names)

# Find most similar pairs
similarities = []
for i in range(n):
    for j in range(i+1, n):
        c1, c2 = cluster_names[i], cluster_names[j]
        v1, v2 = centroids[c1], centroids[c2]
        sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        similarities.append((c1, c2, sim))

# Sort by similarity
similarities.sort(key=lambda x: x[2], reverse=True)

print("\nTOP 10 MOST SIMILAR CLUSTER PAIRS:")
print("-"*60)
for c1, c2, sim in similarities[:10]:
    rep1 = clusters[c1]['representative_words'][:3]
    rep2 = clusters[c2]['representative_words'][:3]
    print(f"{c1} <-> {c2}: {sim:.4f}")
    print(f"  {c1}: {', '.join(rep1)}")
    print(f"  {c2}: {', '.join(rep2)}")
    print()

print("\nTOP 10 MOST DISTANT CLUSTER PAIRS:")
print("-"*60)
for c1, c2, sim in similarities[-10:]:
    rep1 = clusters[c1]['representative_words'][:3]
    rep2 = clusters[c2]['representative_words'][:3]
    print(f"{c1} <-> {c2}: {sim:.4f}")
    print(f"  {c1}: {', '.join(rep1)}")
    print(f"  {c2}: {', '.join(rep2)}")
    print()

# Semantic cluster grouping by threshold
print("="*70)
print("CLUSTER NEIGHBORHOODS (similarity > 0.7)")
print("="*70)

threshold = 0.7
for name in cluster_names:
    neighbors = []
    for c1, c2, sim in similarities:
        if sim >= threshold:
            if c1 == name:
                neighbors.append((c2, sim))
            elif c2 == name:
                neighbors.append((c1, sim))
    
    if neighbors:
        rep = clusters[name]['representative_words'][:4]
        print(f"\n{name}: {', '.join(rep)}")
        for neighbor, sim in sorted(neighbors, key=lambda x: -x[1]):
            n_rep = clusters[neighbor]['representative_words'][:3]
            print(f"  -> {neighbor} ({sim:.3f}): {', '.join(n_rep)}")
