"""Analyze cluster structure and relationships."""

import json
from pathlib import Path

# Load the detailed cluster info
with open('results/topology/topic_clusters_data_driven.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print('='*70)
print('CLUSTER STRUCTURE ANALYSIS')
print('='*70)
print(f"Method: {data['metadata']['method']}")
print(f"k: {data['metadata']['k']}")
print(f"Silhouette: {data['metadata']['silhouette_score']:.4f}")
print(f"Words clustered: {data['metadata']['n_words_filtered']}")
print()

# Show each cluster with representative words
clusters = data['clusters']
sorted_clusters = sorted(clusters.items(), key=lambda x: x[1]['size'], reverse=True)

print("="*70)
print("TOP 12 CLUSTERS BY SIZE")
print("="*70)

for name, info in sorted_clusters[:12]:
    reps = info['representative_words'][:7]
    reps_str = ', '.join(reps)
    print(f"{name} (size={info['size']})")
    print(f"  Representatives: {reps_str}")
    print()

# Semantic grouping analysis
print("="*70)
print("SEMANTIC GROUPING HYPOTHESIS")
print("="*70)

# Group clusters by semantic similarity based on representative words
semantic_groups = {
    "Hardware/Physical": ["cluster_2", "cluster_4"],  # fabrication, wearables
    "ML/AI": ["cluster_6"],  # algorithms
    "Graphics/3D": ["cluster_9", "cluster_11"],  # geometry, graphics
    "Health/Wellbeing": ["cluster_10"],  # health
    "Social/Community": ["cluster_3", "cluster_14"],  # community, education
    "Immersive/VR": ["cluster_12"],  # VR, storytelling
    "Theory/Critical": ["cluster_13"],  # more-than-human, ethics
    "Input/Interaction": ["cluster_17"],  # pointing, stylus
    "Ubiquitous/IoT": ["cluster_19"],  # smartphones, cars
    "Trust/Safety": ["cluster_21"],  # misinformation
    "Communication": ["cluster_20"],  # conversational
}

for group_name, cluster_ids in semantic_groups.items():
    print(f"\n{group_name}:")
    for cid in cluster_ids:
        if cid in clusters:
            info = clusters[cid]
            reps = info['representative_words'][:5]
            print(f"  {cid}: {', '.join(reps)}")
