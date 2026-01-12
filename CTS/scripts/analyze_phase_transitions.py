"""Forensic Atlas: Phase Transition Analysis.

Calculates Topological Change Metrics over time (2010-2024):
1. W(t) = Weighted Change (Sum of abs delta support)
2. D(t) = Structural Dissimilarity (1 - Jaccard index of stable edges)
3. N(t) = New Inflow (Count of newly stable edges)

Outputs:
- Time series data for plotting.
- Forensic Report for detected change points (Top contributing edges + Witnesses).
"""

import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

from gensim.models import Word2Vec

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.phase3_topology.vocabulary import build_year_vocab
from src.phase3_topology.edge_bootstrap import run_edge_support_bootstrap
from src.phase3_topology.witness_index import build_witness_index, get_edge_witnesses

def compute_distance_matrix(words: list[str], model: Word2Vec) -> tuple[list[str], np.ndarray]:
    """Compute cosine distance matrix for words."""
    valid = [w for w in words if w in model.wv]
    if len(valid) < 3:
        return valid, np.array([])
    vectors = np.array([model.wv[w] for w in valid])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors_norm = vectors / (norms + 1e-10)
    cos_sim = np.dot(vectors_norm, vectors_norm.T)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    return valid, np.arccos(cos_sim) / np.pi

def get_year_support(year: int, n_boot: int = 20) -> dict[str, float]:
    """Calculate edge support for a single year."""
    print(f"   Analyzing {year}...")
    model_path = Path(f"models/slices/{year}.model")
    if not model_path.exists():
        print(f"   Model not found for {year}, skipping.")
        return {}

    # Load Vocab & Model
    V_year, df_year, _ = build_year_vocab(year, min_df=3)
    model = Word2Vec.load(str(model_path))
    
    # Select Top Concepts (consistent with main pipeline)
    top_concepts = sorted([w for w in V_year if w in model.wv], 
                          key=lambda w: -df_year.get(w, 0))[:50]
    
    if len(top_concepts) < 10:
        return {}

    valid_words, dist_matrix = compute_distance_matrix(top_concepts, model)
    
    # Run Bootstrap (Fast mode for time series)
    result = run_edge_support_bootstrap(
        valid_words, dist_matrix,
        n_bootstrap=n_boot,
        support_threshold=0.15, # Lower threshold to capture sub-stable movements
        top_k_edges=50,
    )
    
    # Normalize keys to sorted tuple strings
    supports = {}
    for edge_str, val in result.get("edge_support", {}).items():
        parts = edge_str.split("--")
        if len(parts) == 2:
            key = tuple(sorted(parts))
            supports[key] = val
    return supports

def main():
    START_YEAR = 2010
    END_YEAR = 2024
    years = list(range(START_YEAR, END_YEAR + 1))
    
    print("="*60)
    print(f"PHASE TRANSITION ANALYSIS ({START_YEAR}-{END_YEAR})")
    print("="*60)
    
    # 1. Compute Support Time Series (Parallel)
    print(f"\n[Parallel] Computing Edge Supports for {len(years)} years...")
    
    checkpoint_path = Path("results/atlas_reports/phase_transition_checkpoint.json")
    all_supports = {}
    
    # Load checkpoint if exists
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r") as f:
                all_supports = json.load(f)
                print(f"   Loaded checkpoint: {len(all_supports)} years already done.")
        except:
            pass
            
    years_to_process = [y for y in years if str(y) not in all_supports]
    
    if years_to_process:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        
        # Max workers = cpu_count - 2 to save room for OS
        max_workers = min(16, len(years_to_process))
        print(f"   Launching {max_workers} workers for years: {years_to_process}")
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Map year -> future
            futures = {executor.submit(get_year_support, y, n_boot=10): y for y in years_to_process}
            
            for future in as_completed(futures):
                y = futures[future]
                try:
                    supports_tuple = future.result()
                    # Convert to string keys
                    supports_str = {f"{k[0]}--{k[1]}": v for k, v in supports_tuple.items()}
                    all_supports[str(y)] = supports_str
                    print(f"   [Done] Year {y}")
                    
                    # Update checkpoint incrementally (main thread safe)
                    with open(checkpoint_path, "w") as f:
                        json.dump(all_supports, f, indent=2)
                        
                except Exception as e:
                    print(f"   [Error] Year {y}: {e}")
    else:
        print("   All years found in checkpoint.")

    # 2. Calculate Metrics (W, D, N)
    metrics = []
    
    print(f"\nComputing Change Metrics...")
    for i in range(1, len(years)):
        prev_y = years[i-1]
        curr_y = years[i]
        
        S_prev_str = all_supports.get(str(prev_y), {})
        S_curr_str = all_supports.get(str(curr_y), {})
        
        # Union of edges
        all_edges = set(S_prev_str.keys()) | set(S_curr_str.keys())
        
        # W(t): Weighted Change
        w_t = 0.0
        details = [] 
        
        for e_str in all_edges:
            val_p = S_prev_str.get(e_str, 0.0)
            val_c = S_curr_str.get(e_str, 0.0)
            diff = val_c - val_p
            w_t += abs(diff)
            
            if abs(diff) > 0.1: 
                details.append({
                    "edge": e_str,
                    "delta": diff,
                    "abs_delta": abs(diff),
                    "prev": val_p,
                    "curr": val_c
                })
        
        # Sort details by impact
        details.sort(key=lambda x: -x["abs_delta"])
        
        # D(t): Structural Dissimilarity (Jaccard of "Stable" sets)
        threshold = 0.20
        E_prev = {e for e, s in S_prev_str.items() if s >= threshold}
        E_curr = {e for e, s in S_curr_str.items() if s >= threshold}
        
        intersection = len(E_prev & E_curr)
        union = len(E_prev | E_curr)
        jaccard = intersection / union if union > 0 else 0.0
        d_t = 1.0 - jaccard
        
        metrics.append({
            "year": curr_y,
            "W": w_t,
            "D": d_t,
            "top_drivers": details[:5]
        })
        
        print(f"   {curr_y}: W={w_t:.2f}, D={d_t:.2f}")

    # 3. Detect Change Points (Simple Peak Detection)
    # We look for local maxima in W(t)
    w_values = [m["W"] for m in metrics]
    mean_w = np.mean(w_values)
    std_w = np.std(w_values)
    threshold_w = mean_w + 1.0 * std_w # Sigma rule
    
    change_points = [m for m in metrics if m["W"] > threshold_w]
    
    print(f"\nDetected {len(change_points)} Phase Transitions (W > {threshold_w:.2f}):")
    for cp in change_points:
        print(f"   >> Year {cp['year']} (W={cp['W']:.2f})")
    
    # 4. Forensic Explanation for Largest Change Point
    if not change_points:
        # Fallback to max if no threshold crossing (unlikely)
        max_cp = max(metrics, key=lambda x: x["W"])
        change_points = [max_cp]
        
    target_cp = max(change_points, key=lambda x: x["W"])
    target_year = target_cp["year"]
    
    print(f"\n" + "="*60)
    print(f"FORENSIC AUDIT of PHASE TRANSITION: {target_year}")
    print("="*60)
    print(f"Top 5 Drivers of Change:")
    for d in target_cp["top_drivers"]:
        print(f"   {d['edge']:30} delta={d['delta']:+.2f} ({d['prev']:.2f}->{d['curr']:.2f})")
        
    # Retrieve Witnesses for top driver
    top_edge = target_cp["top_drivers"][0]
    u, v = top_edge["edge"].split("--")
    print(f"\nRetrieving evidence for top driver: {top_edge['edge']}...")
    
    # Needs witness index for that specific year
    V_target, _, _ = build_year_vocab(target_year, min_df=3)
    term_to_papers, paper_to_terms, paper_sentences = build_witness_index(target_year, V_target)
    
    witnesses = get_edge_witnesses(u, v, term_to_papers, paper_sentences, max_witnesses=3)
    
    print(f"   Found {len(witnesses)} witnesses:")
    audit_evidence = []
    
    for w in witnesses:
        snip = w.get("snippet", "")[:150].replace("\n", " ")
        print(f"      [{w['paper_id']}] \"{snip}...\"")
        audit_evidence.append(f"[{w['paper_id']}] {snip}")

    # 5. Save Report
    report = {
        "metrics": metrics,
        "change_points": [cp["year"] for cp in change_points],
        "target_audit": {
            "year": target_year,
            "top_drivers": target_cp["top_drivers"],
            "evidence": audit_evidence
        }
    }
    
    out_path = Path("results/atlas_reports/phase_transition_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to: {out_path}")

if __name__ == "__main__":
    main()
