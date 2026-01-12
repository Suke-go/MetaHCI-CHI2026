"""RQ2 Verification: Predictive validity of gap boundary word sets.

Design based on:
- Outcome: ΔDistance (angular distance reduction) + ΔCooccur (co-occurrence increase)
- Control: Size-matched, frequency-matched random word sets
- Gate: Jaccard stability threshold
- Judgment: Boundary sets should outperform controls

Usage:
    python scripts/rq2_verification.py --bootstrap-dir results/bootstrap_v2 --delta 3
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional
from collections import defaultdict
import random

import numpy as np
from gensim.models import Word2Vec

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================
# CORE METRICS
# ============================================================

def angular_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute angular distance (0 to 1 scale)."""
    cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    return float(np.arccos(cos_sim) / np.pi)


def compute_mean_pairwise_distance(words: list[str], model: Word2Vec) -> Optional[float]:
    """Compute mean pairwise angular distance for a word set."""
    valid_words = [w for w in words if w in model.wv]
    if len(valid_words) < 2:
        return None
    
    distances = []
    for i, w1 in enumerate(valid_words):
        for w2 in valid_words[i+1:]:
            dist = angular_distance(model.wv[w1], model.wv[w2])
            distances.append(dist)
    
    return float(np.mean(distances)) if distances else None


def compute_cooccurrence_rate(
    words: list[str],
    corpus_path: Optional[Path] = None,
    year: int = 2024,
) -> Optional[float]:
    """Compute mean pairwise co-occurrence rate for word set."""
    if corpus_path is None or not corpus_path.exists():
        return None
        
    valid_words = list(set(words))  # Dedup
    if len(valid_words) < 2:
        return 0.0
    
    # Efficient counting
    word_indices = {w: i for i, w in enumerate(valid_words)}
    n_words = len(valid_words)
    pair_counts = defaultdict(int)
    n_docs = 0
    
    try:
        with open(corpus_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                n_docs += 1
                line_words = set(line.lower().split())
                
                # Check which target words are present
                present_indices = [
                    word_indices[w] for w in valid_words 
                    if w in line_words
                ]
                
                # Count pairs
                if len(present_indices) >= 2:
                    for i in range(len(present_indices)):
                        for j in range(i + 1, len(present_indices)):
                            idx1, idx2 = present_indices[i], present_indices[j]
                            if idx1 > idx2:
                                idx1, idx2 = idx2, idx1
                            pair_counts[(idx1, idx2)] += 1
                            
        # Compute mean rate
        if n_docs == 0:
            return 0.0
            
        total_pairs = n_words * (n_words - 1) / 2
        sum_rates = sum(count / n_docs for count in pair_counts.values())
        return sum_rates / total_pairs
        
    except Exception as e:
        logger.warning(f"Error reading corpus {corpus_path}: {e}")
        return None


# ============================================================
# OUTCOME COMPUTATION
# ============================================================

def compute_delta_distance(
    words: list[str],
    model_t: Word2Vec,
    model_t_delta: Word2Vec,
) -> Optional[float]:
    """Compute ΔDistance = D(t+Δ) - D(t).
    
    Negative value = convergence (integration)
    """
    dist_t = compute_mean_pairwise_distance(words, model_t)
    dist_t_delta = compute_mean_pairwise_distance(words, model_t_delta)
    
    if dist_t is None or dist_t_delta is None:
        return None
    
    return dist_t_delta - dist_t


def compute_delta_cooccur(
    words: list[str],
    corpus_path_t: Path,
    corpus_path_t_delta: Path,
) -> Optional[float]:
    """Compute ΔCooccur = Rate(t+Δ) - Rate(t).
    
    Positive value = convergence (integration)
    """
    rate_t = compute_cooccurrence_rate(words, corpus_path_t)
    rate_t_delta = compute_cooccurrence_rate(words, corpus_path_t_delta)
    
    if rate_t is None or rate_t_delta is None:
        return None
        
    return rate_t_delta - rate_t


# ============================================================
# CONTROL GROUP DESIGN
# ============================================================

def get_word_frequency(word: str, model: Word2Vec) -> int:
    """Get word frequency from model vocabulary."""
    if word not in model.wv:
        return 0
    return model.wv.get_vecattr(word, 'count')


def sample_control_set(
    boundary_words: list[str],
    topic_vocabulary: list[str],
    model: Word2Vec,
    n_controls: int = 100,
    seed: int = 42,
) -> list[list[str]]:
    """Sample control word sets matched on size and frequency.
    
    Method:
    1. For each boundary word, find candidates with frequency within +/- 20%.
    2. Construct control sets by picking one candidate for each position.
    """
    random.seed(seed)
    
    valid_boundary = [w for w in boundary_words if w in model.wv]
    target_size = len(valid_boundary)
    
    if target_size < 2:
        return []
    
    # Pre-compute frequencies for efficiency
    boundary_freqs = [get_word_frequency(w, model) for w in valid_boundary]
    
    # Filter topic vocab to valid candidates
    candidates = [
        w for w in topic_vocabulary 
        if w in model.wv and w not in boundary_words
    ]
    candidate_freqs = {w: get_word_frequency(w, model) for w in candidates}
    
    # Build candidate pools for each boundary word
    pools = []
    for target_freq in boundary_freqs:
        # Match within +/- 20%
        low = target_freq * 0.8
        high = target_freq * 1.2
        
        matches = [
            w for w in candidates 
            if low <= candidate_freqs[w] <= high
        ]
        
        # Fallback if no matches: relax to +/- 50%
        if not matches:
            low = target_freq * 0.5
            high = target_freq * 1.5
            matches = [
                w for w in candidates 
                if low <= candidate_freqs[w] <= high
            ]
        
        if not matches:
            matches = candidates  # Last resort fallback
            
        pools.append(matches)
    
    # Sample control sets
    control_sets = []
    for i in range(n_controls):
        random.seed(seed + i)
        control = []
        used = set()
        
        for pool in pools:
            # Try to pick unused word
            available = [w for w in pool if w not in used]
            if not available:
                available = pool
            
            w = random.choice(available)
            control.append(w)
            used.add(w)
            
        control_sets.append(control)
    
    return control_sets


# ============================================================
# RQ2 VERIFICATION
# ============================================================

def verify_rq2_for_year(
    year: int,
    delta: int,
    boundary_words: list[str],
    topic_vocabulary: list[str],
    models_cache: dict[int, Word2Vec],
    data_dir: Path = Path("data/corpus"),
    n_controls: int = 100,
    jaccard_threshold: float = 0.15,
    jaccard_score: Optional[float] = None,
) -> dict:
    """Verify RQ2 for a single year.
    
    Returns:
        Dictionary with:
        - passed_gate: whether stability threshold met
        - boundary_delta_d: ΔDistance for boundary set
        - boundary_delta_c: ΔCooccur for boundary set
        - control metrics...
        - hit: whether boundary outperforms control
    """
    target_year = year + delta
    
    if year not in models_cache or target_year not in models_cache:
        return {"error": f"Models not available for {year} or {target_year}"}
    
    model_t = models_cache[year]
    model_t_delta = models_cache[target_year]
    
    corpus_t = data_dir / f"{year}.txt"
    corpus_t_delta = data_dir / f"{target_year}.txt"
    
    # Gate: Check Jaccard stability
    passed_gate = jaccard_score is None or jaccard_score >= jaccard_threshold
    
    # 1. Compute ΔDistance
    boundary_delta_d = compute_delta_distance(boundary_words, model_t, model_t_delta)
    
    # 2. Compute ΔCooccur
    boundary_delta_c = compute_delta_cooccur(boundary_words, corpus_t, corpus_t_delta)
    
    if boundary_delta_d is None:
        return {"error": "Could not compute boundary ΔDistance"}
    
    # Sample and compute control sets
    control_sets = sample_control_set(
        boundary_words, topic_vocabulary, model_t, n_controls
    )
    
    control_delta_ds = []
    control_delta_cs = []
    
    for ctrl in control_sets:
        # Distance
        dd = compute_delta_distance(ctrl, model_t, model_t_delta)
        if dd is not None:
            control_delta_ds.append(dd)
            
        # Cooccur (only calculate if boundary cooccur is valid)
        if boundary_delta_c is not None:
            dc = compute_delta_cooccur(ctrl, corpus_t, corpus_t_delta)
            if dc is not None:
                control_delta_cs.append(dc)
    
    if not control_delta_ds:
        return {"error": "Could not compute control ΔDistances"}
    
    # Statistics
    ctl_mean_d = float(np.mean(control_delta_ds))
    ctl_std_d = float(np.std(control_delta_ds))
    
    ctl_mean_c = float(np.mean(control_delta_cs)) if control_delta_cs else 0.0
    ctl_std_c = float(np.std(control_delta_cs)) if control_delta_cs else 0.0
    
    # Effect sizes
    es_dist = (boundary_delta_d - ctl_mean_d) / ctl_std_d if ctl_std_d > 0 else 0.0
    es_cooccur = (boundary_delta_c - ctl_mean_c) / ctl_std_c if ctl_std_c > 0 else 0.0
    
    # Hit criteria:
    # 1. Boundary distance decreases more than control (Negative ES is good)
    # 2. Boundary cooccur increases more than control (Positive ES is good, if we define delta_c as future - past)
    # Note: earlier we defined delta_c = rate(future) - rate(past). So increase = positive.
    
    hit_dist = boundary_delta_d < ctl_mean_d
    hit_cooccur = boundary_delta_c is not None and boundary_delta_c > ctl_mean_c
    
    # Percentiles
    pct_dist = sum(1 for c in control_delta_ds if boundary_delta_d < c) / len(control_delta_ds)
    pct_cooccur = sum(1 for c in control_delta_cs if boundary_delta_c > c) / len(control_delta_cs) if control_delta_cs else 0.0
    
    return {
        "year": year,
        "target_year": target_year,
        "passed_gate": passed_gate,
        "jaccard_score": jaccard_score,
        "boundary_words": boundary_words,
        
        "delta_dist": {
            "boundary": boundary_delta_d,
            "control_mean": ctl_mean_d,
            "effect_size": es_dist,
            "percentile": pct_dist,
            "hit": hit_dist
        },
        "delta_cooccur": {
            "boundary": boundary_delta_c,
            "control_mean": ctl_mean_c,
            "effect_size": es_cooccur,
            "percentile": pct_cooccur,
            "hit": hit_cooccur
        },
        "hit": hit_dist and hit_cooccur,
        "n_controls": len(control_delta_ds),
    }


def load_bootstrap_results(bootstrap_dir: Path) -> dict:
    """Load all bootstrap results."""
    results = {}
    for f in bootstrap_dir.glob("bootstrap_stability_*.json"):
        year = int(f.stem.split("_")[-1])
        with open(f, "r", encoding="utf-8") as fp:
            results[year] = json.load(fp)
    return results


def load_topic_vocabulary(
    topic: str,
    models_dir: Path,
    year: int = 2024,
) -> list[str]:
    """Load topic vocabulary from cluster expansion."""
    # Try to load from saved clusters
    cluster_file = models_dir.parent / "results" / "topology" / "topic_clusters.json"
    if cluster_file.exists():
        with open(cluster_file, "r", encoding="utf-8") as f:
            clusters = json.load(f)
        if topic in clusters:
            return clusters[topic]
    
    # Fallback: use full model vocabulary
    model_path = models_dir / "slices" / f"{year}.model"
    if model_path.exists():
        model = Word2Vec.load(str(model_path))
        return list(model.wv.key_to_index.keys())[:5000]  # Limit to top 5000
    
    return []


def run_rq2_verification(
    bootstrap_dir: Path,
    models_dir: Path,
    output_dir: Path,
    delta: int = 3,
    n_controls: int = 100,
    jaccard_threshold: float = 0.15,
):
    """Run full RQ2 verification across all years and topics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load bootstrap results
    bootstrap_results = load_bootstrap_results(bootstrap_dir)
    
    if not bootstrap_results:
        logger.error("No bootstrap results found")
        return
    
    logger.info(f"Found bootstrap results for years: {sorted(bootstrap_results.keys())}")
    
    # Determine valid years (need t and t+delta)
    all_years = sorted(bootstrap_results.keys())
    valid_source_years = [y for y in all_years if y + delta <= max(all_years)]
    
    logger.info(f"Valid source years for delta={delta}: {valid_source_years}")
    
    # Load models
    models_cache = {}
    years_needed = set(valid_source_years) | {y + delta for y in valid_source_years}
    
    for year in sorted(years_needed):
        model_path = models_dir / "slices" / f"{year}.model"
        if model_path.exists():
            models_cache[year] = Word2Vec.load(str(model_path))
            logger.info(f"Loaded model for {year}")
    
    # Get topics from first year's results
    sample_year = list(bootstrap_results.keys())[0]
    topics = list(bootstrap_results[sample_year].keys())
    
    all_results = []
    
    for topic in topics:
        logger.info(f"\n{'='*50}")
        logger.info(f"Topic: {topic}")
        logger.info(f"{'='*50}")
        
        # Load topic vocabulary
        topic_vocab = load_topic_vocabulary(topic, models_dir)
        
        for year in valid_source_years:
            if topic not in bootstrap_results.get(year, {}):
                continue
            
            topic_data = bootstrap_results[year][topic]
            gap_data = topic_data.get("gap_stability", {})
            
            # Extract boundary words
            consensus = gap_data.get("consensus_boundary", [])
            top_words = gap_data.get("top_boundary_words", [])
            boundary_words = list(consensus) + [w for w, f in top_words if w not in consensus and f >= 0.1]
            boundary_words = boundary_words[:10]
            
            jaccard_score = gap_data.get("mean_jaccard")
            
            result = verify_rq2_for_year(
                year=year,
                delta=delta,
                boundary_words=boundary_words,
                topic_vocabulary=topic_vocab,
                models_cache=models_cache,
                n_controls=n_controls,
                jaccard_threshold=jaccard_threshold,
                jaccard_score=jaccard_score,
            )
            
            result["topic"] = topic
            all_results.append(result)
            
            if "error" not in result:
                hit_state = "✓ HIT" if result["hit"] else "✗ MISS"
                gate = "GATE:OK" if result["passed_gate"] else "GATE:FAIL"
                
                dist = result["delta_dist"]
                cooc = result["delta_cooccur"]
                
                logger.info(
                    f"  {year}→{year+delta}: {hit_state} | {gate}\n"
                    f"    Dist: Δ={dist['boundary']:.4f} vs ctrl={dist['control_mean']:.4f} | ES={dist['effect_size']:.2f} | P={dist['percentile']:.0%}\n"
                    f"    Cooc: Δ={cooc['boundary']:.4f} vs ctrl={cooc['control_mean']:.4f} | ES={cooc['effect_size']:.2f} | P={cooc['percentile']:.0%}"
                )
            else:
                logger.warning(f"  {year}: {result['error']}")
    
    # Summary
    valid_results = [r for r in all_results if "error" not in r]
    gated_results = [r for r in valid_results if r["passed_gate"]]
    hits = [r for r in gated_results if r["hit"]]
    
    logger.info(f"\n{'='*60}")
    logger.info("SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Total analyses: {len(valid_results)}")
    logger.info(f"Passed gate: {len(gated_results)}")
    logger.info(f"Hits: {len(hits)}")
    logger.info(f"Hit rate (gated): {len(hits)/len(gated_results)*100:.1f}%" if gated_results else "N/A")
    
    if valid_results:
        # Distance effect sizes
        es_dist = [r["delta_dist"]["effect_size"] for r in valid_results]
        mean_es_dist = np.mean(es_dist)
        
        # Cooccur effect sizes
        es_cooc = [r["delta_cooccur"]["effect_size"] for r in valid_results]
        mean_es_cooc = np.mean(es_cooc)
        
        logger.info(f"Mean ES (Distance): {mean_es_dist:.3f}")
        logger.info(f"Mean ES (Cooccur):  {mean_es_cooc:.3f}")
        
        if mean_es_dist < -0.5:
            logger.info("→ STRONG EVIDENCE: Boundary sets converge more than controls")
        elif mean_es_dist < 0:
            logger.info("→ MODERATE EVIDENCE: Boundary sets tend to converge more")
        else:
            logger.info("→ NO EVIDENCE: Boundary sets do not outperform controls")
    
    # Save results
    output_file = output_dir / "rq2_verification.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "delta": delta,
                "n_controls": n_controls,
                "jaccard_threshold": jaccard_threshold,
            },
            "summary": {
                "total": len(valid_results),
                "gated": len(gated_results),
                "hits": len(hits),
                "hit_rate": len(hits)/len(gated_results) if gated_results else None,
                "mean_es_dist": float(np.mean([r["delta_dist"]["effect_size"] for r in valid_results])) if valid_results else None,
                "mean_es_cooc": float(np.mean([r["delta_cooccur"]["effect_size"] for r in valid_results])) if valid_results else None,
            },
            "results": all_results,
        }, f, indent=2, ensure_ascii=False)
    
    logger.info(f"\nResults saved to {output_file}")
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description="RQ2 Verification")
    parser.add_argument("--bootstrap-dir", type=Path, default=Path("results/bootstrap_v2"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rq2"))
    parser.add_argument("--delta", type=int, default=3, help="Years ahead")
    parser.add_argument("--n-controls", type=int, default=100)
    parser.add_argument("--jaccard-threshold", type=float, default=0.15)
    
    args = parser.parse_args()
    
    run_rq2_verification(
        bootstrap_dir=args.bootstrap_dir,
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        delta=args.delta,
        n_controls=args.n_controls,
        jaccard_threshold=args.jaccard_threshold,
    )


if __name__ == "__main__":
    main()
