"""Comprehensive Atlas Analysis: S4 Coverage + Δsupport.

Outputs:
1. Witness coverage for all 15 stable edges
2. Δsupport (2024 vs 2010-2015 baseline)
3. Non-AI emergent edges
"""

import json
import numpy as np
import sys
from pathlib import Path
from collections import Counter
from gensim.models import Word2Vec

# Add project root to sys.path to allow importing from src
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.phase3_topology.vocabulary import build_year_vocab
from src.phase3_topology.edge_bootstrap import run_edge_support_bootstrap
from src.phase3_topology.witness_index import build_witness_index, get_edge_witnesses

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


def get_edge_support_for_year(year: int, concepts: list[str]) -> dict[tuple, float]:
    """Compute edge support for a specific year."""
    model_path = Path(f"models/slices/{year}.model")
    if not model_path.exists():
        return {}
    
    model = Word2Vec.load(str(model_path))
    valid_words, dist_matrix = compute_distance_matrix(concepts, model)
    
    if len(valid_words) < 10:
        return {}
    
    result = run_edge_support_bootstrap(
        valid_words, dist_matrix,
        n_bootstrap=10,
        support_threshold=0.15,
        top_k_edges=50,
    )
    
    edge_support = {}
    for edge_str, support in result.get("edge_support", {}).items():
        parts = edge_str.split("--")
        if len(parts) == 2:
            edge_support[tuple(sorted(parts))] = support
    
    return edge_support


def generate_bipartite_null(term_to_papers: dict[str, set[str]], seed: int = None) -> dict[str, set[str]]:
    """Generate a null term-to-paper mapping preserving term DF and paper length.
    
    This breaks the semantic link between terms and papers while keeping:
    1. How often each term appears (DF)
    2. How many terms each paper has (Paper Length)
    """
    if seed is not None:
        np.random.seed(seed)
        
    # 1. Flatten to edge list (terms) and (papers)
    terms_flattened = []
    papers_flattened = []
    
    for term, papers in term_to_papers.items():
        for p in papers:
            terms_flattened.append(term)
            papers_flattened.append(p)
            
    # 2. Shuffle papers relative to terms
    # We shuffle papers_flattened to reassign which paper each term instance belongs to
    np.random.shuffle(papers_flattened)
    
    # 3. Rebuild index
    null_index = {t: set() for t in term_to_papers}
    
    for term, paper in zip(terms_flattened, papers_flattened):
        null_index[term].add(paper)
        
    return null_index


def is_trivial_edge(u: str, v: str, dist_matrix_lookup: dict) -> bool:
    """Filter out trivial edges (synonyms, subsets, high cosine sim)."""
    # 1. Substring / Subset check
    if u in v or v in u:
        return True
        
    # 2. Geo-Similarity check (if too close, likely synonyms)
    # Distance < 0.15 implies cos_sim > ~0.9
    pair = tuple(sorted((u, v)))
    dist = dist_matrix_lookup.get(pair, 1.0)
    if dist < 0.15:
        return True
        
    # 3. Explicit blacklist
    trivial_pairs = [
        ({"education", "learning"}),
        ({"ai", "artificial_intelligence"}),
        ({"vr", "virtual_reality"}),
        ({"human", "user"}),
    ]
    edge_set = {u, v}
    for bad_pair in trivial_pairs:
        if bad_pair == edge_set:
            return True
            
    return False


def main():
    print("=" * 60)
    print("FORENSIC ATLAS: S4 + Δsupport ANALYSIS (REPAIRED)")
    print("=" * 60)
    
    # Build 2024 vocabulary and witness index
    print("\n[1] Building 2024 vocabulary and witness index...")
    V_2024, df_2024, _ = build_year_vocab(2024, min_df=3)
    term_to_papers, paper_to_terms, paper_sentences = build_witness_index(2024, V_2024)
    
    # Load 2024 model and compute edge support
    print("\n[2] Computing 2024 edge support...")
    model = Word2Vec.load("models/slices/2024.model")
    top_concepts = sorted([w for w in V_2024 if w in model.wv], 
                          key=lambda w: -df_2024.get(w, 0))[:50]
    
    valid_words, dist_matrix = compute_distance_matrix(top_concepts, model)
    
    # Helpers for easy distance lookup
    # word_to_idx = {w: i for i, w in enumerate(valid_words)} # Not strictly needed if lookup is by tuple
    dist_lookup = {}
    for i in range(len(valid_words)):
        for j in range(i + 1, len(valid_words)):
            u, v = valid_words[i], valid_words[j]
            d = dist_matrix[i, j]
            dist_lookup[tuple(sorted((u, v)))] = d

    result_2024 = run_edge_support_bootstrap(
        valid_words, dist_matrix,
        n_bootstrap=20,
        support_threshold=0.20,
        top_k_edges=20,
    )
    
    stable_edges_2024 = result_2024.get("stable_edges", [])
    edge_support_2024 = result_2024.get("edge_support", {})
    
    print(f"   Stable edges (2024): {len(stable_edges_2024)}")
    
    # Check witness for ALL stable edges
    print("\n[3] Checking witness coverage for all edges...")
    edge_analysis = []
    for edge_str in stable_edges_2024:
        parts = edge_str.split("--")
        if len(parts) != 2:
            continue
        u, v = parts
        
        # Calculate witness count (intersection of papers)
        papers_u = term_to_papers.get(u, set())
        papers_v = term_to_papers.get(v, set())
        witness_ids = papers_u & papers_v
        
        # Only fetch snippets for reporting, but count is cheap
        support = edge_support_2024.get(edge_str, 0)
        
        edge_analysis.append({
            "edge": edge_str,
            "u": u,
            "v": v,
            "support_2024": support,
            "witness_count": len(witness_ids),
            "witness_ids": witness_ids, # Store for reporting
        })
    
    # Fill snippets only for top ones to save time? 
    # Actually user wants snippets for S4 report.
    # We'll do it on demand or just for all (it's small)
    for e in edge_analysis:
        e["witnesses"] = get_edge_witnesses(e["u"], e["v"], term_to_papers, paper_sentences, max_witnesses=3)

    # Sort by witness count
    edge_analysis.sort(key=lambda x: (-x["witness_count"], -x["support_2024"]))
    
    # S4 Report
    print("\n" + "=" * 60)
    print("S4: WITNESS COVERAGE REPORT")
    print("=" * 60)
    
    witness_2plus = sum(1 for e in edge_analysis if e["witness_count"] >= 2)
    witness_1 = sum(1 for e in edge_analysis if e["witness_count"] == 1)
    witness_0 = sum(1 for e in edge_analysis if e["witness_count"] == 0)
    
    print(f"\nTotal stable edges: {len(edge_analysis)}")
    print(f"  witness >= 2: {witness_2plus} ({100*witness_2plus/max(1,len(edge_analysis)):.0f}%)")
    print(f"  witness == 1: {witness_1}")
    print(f"  witness == 0: {witness_0}")
    
    print(f"\nS4 Gate: {'PASS' if witness_2plus >= 5 else 'FAIL'} (target: 5+, got: {witness_2plus})")
    
    print("\n--- All Edges with Witness ---")
    for e in edge_analysis:
        w_count = e["witness_count"]
        marker = "**" if w_count >= 2 else "  "
        print(f"{marker} {e['edge']:35} support={e['support_2024']:.3f}  witness={w_count}")
        if e["witnesses"]:
            snippet = e["witnesses"][0].get("snippet", "")[:80]
            print(f"      \"{snippet}...\"")
    
    # Δsupport: Compare with baseline years
    print("\n" + "=" * 60)
    print("Δsupport: NOVELTY ANALYSIS")
    print("=" * 60)
    
    # Get edge support for baseline years
    baseline_years = [2012, 2013, 2014, 2015]
    baseline_supports = {}
    
    for year in baseline_years:
        print(f"\n   Computing edge support for {year}...")
        year_support = get_edge_support_for_year(year, top_concepts)
        for edge, support in year_support.items():
            if edge not in baseline_supports:
                baseline_supports[edge] = []
            baseline_supports[edge].append(support)
    
    # Compute Δsupport
    print("\n--- Δsupport Rankings ---")
    delta_analysis = []
    
    for e in edge_analysis:
        edge_tuple = tuple(sorted((e["u"], e["v"])))
        
        support_2024 = e["support_2024"]
        baseline_vals = baseline_supports.get(edge_tuple, [])
        support_baseline = np.mean(baseline_vals) if baseline_vals else 0
        delta = support_2024 - support_baseline
        
        # Classification
        if support_baseline <= 0.05 and support_2024 >= 0.20:
            category = "EMERGENT"
        elif support_baseline >= 0.15 and support_2024 >= 0.20:
            category = "BACKBONE"
        elif support_baseline >= 0.15 and support_2024 <= 0.10:
            category = "FADING"
        else:
            category = "MIXED"
        
        # Is it AI-related?
        is_ai = any(x in e["edge"] for x in ["ai", "llm", "ml", "gpt", "neural", "learning"])
        
        # Is strict trivial?
        trivial = is_trivial_edge(e["u"], e["v"], dist_lookup)
        
        delta_analysis.append({
            "edge": e["edge"],
            "support_2024": support_2024,
            "support_baseline": support_baseline,
            "delta": delta,
            "category": category,
            "witness_count": e["witness_count"],
            "is_ai": is_ai,
            "is_trivial": trivial,
        })
    
    # Sort by differential
    delta_analysis.sort(key=lambda x: -x["delta"])
    
    print("\nTop 10 by Δsupport (Raw):")
    for i, d in enumerate(delta_analysis[:10], 1):
        ai_marker = "[AI]" if d["is_ai"] else "    "
        triv_marker = "[TRIV]" if d["is_trivial"] else ""
        print(f"{i:2}. {ai_marker}{triv_marker} {d['edge']:35} Δ={d['delta']:+.3f} ({d['category']}) w={d['witness_count']}")
    
    # Non-AI emergent (Filtered)
    print("\n--- Non-AI EMERGENT Edges (S6 Candidates) ---")
    # Filters: Emergent AND Non-AI AND Not-Trivial AND Witness >= 1
    non_ai_emergent = [d for d in delta_analysis 
                       if d["category"] == "EMERGENT" 
                       and not d["is_ai"] 
                       and not d["is_trivial"] 
                       and d["witness_count"] >= 1]
    
    if non_ai_emergent:
        for d in non_ai_emergent[:10]:
            print(f"  {d['edge']:35} Δ={d['delta']:+.3f}  w={d['witness_count']}")
    else:
        print("  (none found matching criteria)")
    
    # ========================================
    # S5: Matched-Null Significance Test (REPAIRED)
    # ========================================
    print("\n" + "=" * 60)
    print("S5: MATCHED-NULL SIGNIFICANCE TEST (DF-Preserving Shuffle)")
    print("=" * 60)
    
    # Statistic: Number of 'Stable Edges' that still have >= 1 witness in Null text
    # Hypothesis: If edges are structurally real, they should appear in text > chance.
    # Null: Edges are random artifacts of frequencies.
    
    observed_valid_witness_count = sum(1 for e in edge_analysis if e["witness_count"] >= 1)
    
    n_perms = 100
    null_valid_counts = []
    
    print(f"\n   Running {n_perms} Bipartite Shuffles (preserving DF and Paper Length)...")
    for perm_i in range(n_perms):
        # 1. Shuffle text structure
        null_term_map = generate_bipartite_null(term_to_papers, seed=perm_i)
        
        # 2. Re-evaluate VALIDITY of the SAME stable edges in this null text
        # (We verify if the "Geometric Edges" are supported by "Null Text")
        current_null_valid = 0
        for e in edge_analysis:
            u, v = e["u"], e["v"]
            # Check intersection in null map
            null_p_u = null_term_map.get(u, set())
            null_p_v = null_term_map.get(v, set())
            # Intersection > 0?
            if not null_p_u.isdisjoint(null_p_v):
                current_null_valid += 1
        
        null_valid_counts.append(current_null_valid)
        
        if (perm_i + 1) % 20 == 0:
            print(f"      Completed {perm_i + 1}/{n_perms}...")
    
    null_mean = np.mean(null_valid_counts)
    null_std = np.std(null_valid_counts)
    z_score = (observed_valid_witness_count - null_mean) / (null_std + 1e-10)
    
    print(f"\n   Statistic: Count of Geometric Edges with Witness >= 1")
    print(f"   Observed: {observed_valid_witness_count}")
    print(f"   Null: mean={null_mean:.1f}, std={null_std:.2f}")
    print(f"   Z-score: {z_score:.2f}")
    
    # One-tailed p-value (Observed > Null)
    p_value = 1.0 - (sum(1 for x in null_valid_counts if x < observed_valid_witness_count) / n_perms)
    
    s5_pass = p_value <= 0.05
    print(f"   p-value: {p_value:.3f}")
    print(f"S5 Gate: {'PASS' if s5_pass else 'FAIL'} (p <= 0.05)")
    
    # ========================================
    # S6: Top-20 Novelty Gate
    # ========================================
    print("\n" + "=" * 60)
    print("S6: TOP-20 NOVELTY GATE")
    print("=" * 60)
    
    print(f"   Found {len(non_ai_emergent)} Non-AI Emergent Edges (Unique, Non-Trivial, Witnessed)")
    s6_pass = len(non_ai_emergent) >= 3
    print(f"S6 Gate: {'PASS' if s6_pass else 'FAIL'} (target: >=3)")

    # Summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY FOR CHI SUBMISSION")
    print("=" * 60)
    print(f"  S4 Coverage: {witness_2plus}/{len(edge_analysis)} edges have witness >= 2 → {'PASS' if witness_2plus >= 5 else 'FAIL'}")
    print(f"  S5 Matched-Null: z={z_score:.2f}, p={p_value:.3f} → {'PASS' if s5_pass else 'FAIL'}")
    print(f"  S6 Novelty: {len(non_ai_emergent)} valid non-AI emergent edges → {'PASS' if s6_pass else 'FAIL'}")
    
    all_pass = (witness_2plus >= 5) and s5_pass and s6_pass
    print(f"\n  OVERALL: {'ALL GATES PASS [OK]' if all_pass else 'NEEDS REVISION'}")
    
    # Write JSON report
    report = {
        "S4": {
            "pass": witness_2plus >= 5, 
            "witness_2plus": witness_2plus
        },
        "S5": {
            "pass": s5_pass,
            "z_score": z_score,
            "p_value": p_value,
            "observed": observed_valid_witness_count,
            "null_mean": null_mean,
            "null_std": null_std
        },
        "S6": {
            "pass": s6_pass,
            "count": len(non_ai_emergent),
            "items": [d["edge"] for d in non_ai_emergent]
        },
        "edges": delta_analysis
    }
    
    out_path = Path("results/atlas_reports/s4_s6_gate_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved to: {out_path}")

if __name__ == "__main__":
    main()
