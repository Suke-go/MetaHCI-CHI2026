"""S5' Time-Shifted Audit (Forward Auditing).

Tests if Topological Edges formatted in Year T are statistically supported
by text witnesses in Year T+Delta (Future).

Configuration:
    Train Year: 2015
    Test Year: 2018
    Statistic: Count of 2015-Edges that have Witness >= 1 in 2018
    Null: 2018-Text Bipartite Shuffle (DF-Preserving)
"""

import sys
import json
import numpy as np
from pathlib import Path
from collections import Counter
from gensim.models import Word2Vec

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.phase3_topology.vocabulary import build_year_vocab
from src.phase3_topology.edge_bootstrap import run_edge_support_bootstrap
from src.phase3_topology.witness_index import build_witness_index

# Re-use helper from main script (copy-pasted for standalone safety)
def generate_bipartite_null(term_to_papers: dict[str, set[str]], seed: int = None) -> dict[str, set[str]]:
    """Generate a null term-to-paper mapping preserving term DF and paper length."""
    if seed is not None:
        np.random.seed(seed)
    
    terms_flattened = []
    papers_flattened = []
    
    for term, papers in term_to_papers.items():
        for p in papers:
            terms_flattened.append(term)
            papers_flattened.append(p)
            
    np.random.shuffle(papers_flattened)
    
    null_index = {t: set() for t in term_to_papers}
    for term, paper in zip(terms_flattened, papers_flattened):
        null_index[term].add(paper)
        
    return null_index

def compute_distance_matrix(words: list[str], model: Word2Vec) -> tuple[list[str], np.ndarray]:
    valid = [w for w in words if w in model.wv]
    if len(valid) < 3:
        return valid, np.array([])
    vectors = np.array([model.wv[w] for w in valid])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors_norm = vectors / (norms + 1e-10)
    cos_sim = np.dot(vectors_norm, vectors_norm.T)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    return valid, np.arccos(cos_sim) / np.pi

def main():
    TRAIN_YEAR = 2021
    TEST_YEAR = 2022
    
    print("=" * 60)
    print(f"S5' TIME-SHIFTED AUDIT: {TRAIN_YEAR} (Train) -> {TEST_YEAR} (Test)")
    print("=" * 60)
    
    # 1. Train Phase: Extract Stable Edges from 2015 Geometry
    print(f"\n[1] Extracting Stable Edges from {TRAIN_YEAR} Geometry...")
    V_train, df_train, _ = build_year_vocab(TRAIN_YEAR, min_df=3)
    model_train = Word2Vec.load(f"models/slices/{TRAIN_YEAR}.model")
    
    # Select top concepts by DF in TRAIN year
    top_concepts = sorted([w for w in V_train if w in model_train.wv], 
                          key=lambda w: -df_train.get(w, 0))[:50]
    
    valid_words, dist_matrix = compute_distance_matrix(top_concepts, model_train)
    
    # Run Bootstrap on 2015 (Standard Params)
    result_train = run_edge_support_bootstrap(
        valid_words, dist_matrix,
        n_bootstrap=20,          # Fast but robust enough
        support_threshold=0.20,
        top_k_edges=20,
    )
    
    stable_edges = result_train.get("stable_edges", [])
    print(f"   Generated {len(stable_edges)} stable edges from {TRAIN_YEAR}.")
    print(f"   Examples: {stable_edges[:3]}")
    
    if len(stable_edges) < 3:
        print("!! Too few edges to audit. Aborting.")
        return

    # 2. Test Phase: Load 2018 Text Witness Index
    print(f"\n[2] Loading {TEST_YEAR} Text Witnesses...")
    # NOTE: We use V_test to index, but we only care about terms in V_train that are also in V_test
    V_test, _, _ = build_year_vocab(TEST_YEAR, min_df=3)
    term_to_papers_test, _, _ = build_witness_index(TEST_YEAR, V_test)
    
    # 3. Compute Observed Witness Count in 2018
    print(f"\n[3] measuring Witness Support in {TEST_YEAR}...")
    
    def count_valid_witnesses(edges, term_map):
        count = 0
        for edge_str in edges:
            parts = edge_str.split("--")
            if len(parts) != 2: continue
            u, v = parts
            
            # Check overlap in TEST map
            # Terms might not exist in 2018 vocab, handle gracefully
            p_u = term_map.get(u, set())
            p_v = term_map.get(v, set())
            
            if not p_u.isdisjoint(p_v):
                count += 1
        return count
    
    observed_count = count_valid_witnesses(stable_edges, term_to_papers_test)
    print(f"   Observed Edges with Witness >= 1 in {TEST_YEAR}: {observed_count}/{len(stable_edges)}")
    
    # 4. Null Hypothesis: Bipartite Shuffle on 2018 Text
    print(f"\n[4] Running Null Test (Forward Auditing)...")
    n_perms = 20
    null_counts = []
    
    for i in range(n_perms):
        null_map = generate_bipartite_null(term_to_papers_test, seed=i)
        c = count_valid_witnesses(stable_edges, null_map)
        null_counts.append(c)
        if (i+1) % 20 == 0:
            print(f"   Permutation {i+1}/{n_perms}...")
            
    null_mean = np.mean(null_counts)
    null_std = np.std(null_counts)
    z_score = (observed_count - null_mean) / (null_std + 1e-10)
    p_value = 1.0 - (sum(1 for x in null_counts if x < observed_count) / n_perms)
    
    print(f"\n" + "="*40)
    print(f"RESULTS: S5' Forward Audit ({TRAIN_YEAR}->{TEST_YEAR})")
    print(f"="*40)
    print(f"  Observed (Future Witness): {observed_count}")
    print(f"  Null (Future Chance):      {null_mean:.2f} ± {null_std:.2f}")
    print(f"  Z-Score:                   {z_score:.2f}")
    print(f"  p-value:                   {p_value:.3f}")
    
    pass_audit = p_value <= 0.05
    print(f"\n  AUDIT JUDGMENT: {'PASS [STRONG]' if pass_audit else 'FAIL [WEAK]'}")
    
    # Save small report
    report = {
        "train_year": TRAIN_YEAR,
        "test_year": TEST_YEAR,
        "observed": observed_count,
        "null_mean": null_mean,
        "z_score": z_score,
        "p_value": p_value,
        "stable_edges": stable_edges
    }
    with open("results/atlas_reports/s5_audit_report.json", "w") as f:
        json.dump(report, f, indent=2)

if __name__ == "__main__":
    main()
