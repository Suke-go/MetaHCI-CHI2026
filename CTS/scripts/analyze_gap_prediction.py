"""Gap prediction analysis: RQ2 validation.

Validates whether boundary word sets at time t predict structural change at t+Δ.

Key metrics:
1. Distance change: Do boundary word pairs get closer over time?
2. Co-occurrence change: Does co-occurrence frequency increase?
3. Semantic drift: How does embedding similarity evolve?

Usage:
    python scripts/analyze_gap_prediction.py --years 1999-2024 --topic ai_ml
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional
from collections import defaultdict

import numpy as np
from gensim.models import Word2Vec

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm_product < 1e-10:
        return 0.0
    return float(np.dot(v1, v2) / norm_product)


def angular_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute angular distance (0 to 1 scale)."""
    cos_sim = cosine_similarity(v1, v2)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    return float(np.arccos(cos_sim) / np.pi)


def load_boundary_words(results_dir: Path, year: int) -> dict[str, list[str]]:
    """Load boundary word sets from bootstrap results."""
    stability_file = results_dir / f"bootstrap_stability_{year}.json"
    
    if not stability_file.exists():
        return {}
    
    with open(stability_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    boundary_words = {}
    for topic, topic_data in data.items():
        gap_data = topic_data.get("gap_stability", {})
        
        # Get consensus boundary words (appear in >50% of bootstrap samples)
        consensus = gap_data.get("consensus_boundary", [])
        
        # Always extend with top boundary words to ensure enough pairs
        top_words = gap_data.get("top_boundary_words", [])
        top_word_list = [w for w, freq in top_words if freq >= 0.1]  # At least 10% frequency
        
        # Combine: consensus first, then top words not in consensus
        combined = list(consensus)
        for w in top_word_list:
            if w not in combined:
                combined.append(w)
        
        boundary_words[topic] = combined[:10]  # Limit to top 10
    
    return boundary_words


def analyze_distance_evolution(
    boundary_words: list[str],
    models_dir: Path,
    start_year: int,
    delta_years: int = 3,
    end_year: int = 2024,
) -> list[dict]:
    """Track how distances between boundary words evolve over time.
    
    Returns list of records:
    {year, word_pair, distance, delta_from_start}
    """
    records = []
    
    # Load models for relevant years
    models_cache = {}
    years_to_load = list(range(start_year, min(end_year + 1, start_year + delta_years * 3 + 1)))
    
    for year in years_to_load:
        model_path = models_dir / "slices" / f"{year}.model"
        if model_path.exists():
            try:
                models_cache[year] = Word2Vec.load(str(model_path))
            except Exception as e:
                logger.warning(f"Failed to load model for {year}: {e}")
    
    if not models_cache:
        return records
    
    # Generate word pairs from boundary words
    word_pairs = []
    for i, w1 in enumerate(boundary_words):
        for w2 in boundary_words[i+1:]:
            word_pairs.append((w1, w2))
    
    # Track distance evolution
    for year in sorted(models_cache.keys()):
        model = models_cache[year]
        
        for w1, w2 in word_pairs:
            if w1 not in model.wv or w2 not in model.wv:
                continue
            
            dist = angular_distance(model.wv[w1], model.wv[w2])
            
            records.append({
                "year": year,
                "word_pair": f"{w1}-{w2}",
                "w1": w1,
                "w2": w2,
                "angular_distance": dist,
            })
    
    # Compute delta from start year
    if records:
        baseline = {}
        for r in records:
            if r["year"] == start_year:
                baseline[r["word_pair"]] = r["angular_distance"]
        
        for r in records:
            if r["word_pair"] in baseline:
                r["delta_from_start"] = r["angular_distance"] - baseline[r["word_pair"]]
    
    return records


def compute_prediction_metrics(
    topic: str,
    source_year: int,
    bootstrap_dir: Path,
    models_dir: Path,
    delta_years: int = 3,
) -> dict:
    """Compute prediction validation metrics for a single topic/year.
    
    RQ2: Do boundary word sets at t predict structural change at t+Δ?
    
    Returns:
        Dictionary with:
        - boundary_words: list of boundary words at source_year
        - mean_distance_change: average distance reduction from t to t+Δ
        - converging_pairs: count of pairs that got closer
        - diverging_pairs: count of pairs that got farther
    """
    # Load boundary words
    boundary_data = load_boundary_words(bootstrap_dir, source_year)
    
    if topic not in boundary_data or not boundary_data[topic]:
        return {"error": f"No boundary words for {topic} in {source_year}"}
    
    boundary_words = boundary_data[topic]
    
    # Track distance evolution
    evolution_records = analyze_distance_evolution(
        boundary_words,
        models_dir,
        start_year=source_year,
        delta_years=delta_years,
    )
    
    if not evolution_records:
        return {"error": "No evolution data available"}
    
    # Group by word pair and compute change
    pair_changes = defaultdict(list)
    for r in evolution_records:
        pair_changes[r["word_pair"]].append((r["year"], r["angular_distance"]))
    
    converging = 0
    diverging = 0
    distance_changes = []
    
    target_year = source_year + delta_years
    
    for pair, year_dists in pair_changes.items():
        year_dists.sort(key=lambda x: x[0])
        
        start_dist = None
        end_dist = None
        
        for year, dist in year_dists:
            if year == source_year:
                start_dist = dist
            if year == target_year:
                end_dist = dist
        
        if start_dist is not None and end_dist is not None:
            change = end_dist - start_dist
            distance_changes.append(change)
            
            if change < -0.01:  # Threshold for meaningful convergence
                converging += 1
            elif change > 0.01:  # Threshold for meaningful divergence
                diverging += 1
    
    return {
        "topic": topic,
        "source_year": source_year,
        "target_year": target_year,
        "boundary_words": boundary_words,
        "n_pairs_analyzed": len(distance_changes),
        "mean_distance_change": float(np.mean(distance_changes)) if distance_changes else None,
        "std_distance_change": float(np.std(distance_changes)) if distance_changes else None,
        "converging_pairs": converging,
        "diverging_pairs": diverging,
        "convergence_ratio": converging / len(distance_changes) if distance_changes else None,
        "evolution_records": evolution_records,
    }


def run_full_prediction_analysis(
    bootstrap_dir: Path,
    models_dir: Path,
    output_dir: Path,
    topics: Optional[list[str]] = None,
    source_years: Optional[list[int]] = None,
    delta_years: int = 3,
):
    """Run prediction validation across all topics and years."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Default: all available years with bootstrap data
    if source_years is None:
        bootstrap_files = list(bootstrap_dir.glob("bootstrap_stability_*.json"))
        source_years = sorted([int(f.stem.split("_")[-1]) for f in bootstrap_files])
    
    if not source_years:
        logger.error("No bootstrap results found")
        return
    
    # Load topic list from first available bootstrap file
    if topics is None:
        sample_data = load_boundary_words(bootstrap_dir, source_years[0])
        topics = list(sample_data.keys())
    
    logger.info(f"Running prediction analysis:")
    logger.info(f"  Source years: {source_years}")
    logger.info(f"  Topics: {topics}")
    logger.info(f"  Delta: {delta_years} years")
    
    all_results = []
    
    for year in source_years:
        # Skip if target year would exceed available data
        target_year = year + delta_years
        if target_year > 2024:
            logger.info(f"Skipping {year} (target {target_year} exceeds 2024)")
            continue
        
        for topic in topics:
            logger.info(f"Analyzing {topic} @ {year} -> {target_year}")
            
            result = compute_prediction_metrics(
                topic=topic,
                source_year=year,
                bootstrap_dir=bootstrap_dir,
                models_dir=models_dir,
                delta_years=delta_years,
            )
            
            if "error" not in result:
                logger.info(f"  Boundary words: {result['boundary_words']}")
                logger.info(f"  Mean distance change: {result['mean_distance_change']:.4f}" 
                           if result['mean_distance_change'] else "  No data")
                logger.info(f"  Convergence ratio: {result['convergence_ratio']:.2%}"
                           if result['convergence_ratio'] else "")
            else:
                logger.warning(f"  {result['error']}")
            
            all_results.append(result)
    
    # Save results
    output_file = output_dir / "gap_prediction_analysis.json"
    
    # Remove evolution records for summary file (too large)
    summary_results = []
    for r in all_results:
        summary = {k: v for k, v in r.items() if k != "evolution_records"}
        summary_results.append(summary)
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Results saved to {output_file}")
    
    # Summary statistics
    valid_results = [r for r in all_results if "error" not in r and r.get("mean_distance_change") is not None]
    
    if valid_results:
        mean_changes = [r["mean_distance_change"] for r in valid_results]
        conv_ratios = [r["convergence_ratio"] for r in valid_results]
        
        logger.info("")
        logger.info("=" * 50)
        logger.info("SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Total analyses: {len(valid_results)}")
        logger.info(f"Overall mean distance change: {np.mean(mean_changes):.4f}")
        logger.info(f"Overall convergence ratio: {np.mean(conv_ratios):.2%}")
        
        # Negative change = convergence (pairs getting closer)
        if np.mean(mean_changes) < 0:
            logger.info("→ Boundary word pairs tend to CONVERGE over time (supports RQ2)")
        else:
            logger.info("→ Boundary word pairs tend to DIVERGE over time (does not support RQ2)")
    
    return all_results


def run_backward_analysis(
    bootstrap_dir: Path,
    models_dir: Path,
    output_dir: Path,
    reference_year: int = 2024,
    start_year: int = 1999,
    topics: Optional[list[str]] = None,
):
    """Trace boundary words from reference year backward through history.
    
    This approach uses 2024 boundary words and traces their distance evolution
    backward to see if they were indeed far apart in the past.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load boundary words from reference year
    boundary_data = load_boundary_words(bootstrap_dir, reference_year)
    
    if not boundary_data:
        logger.error(f"No boundary words found for {reference_year}")
        return
    
    if topics is None:
        topics = list(boundary_data.keys())
    
    logger.info(f"Backward analysis: tracing {reference_year} boundary words to {start_year}")
    logger.info(f"Topics: {topics}")
    
    # Load all year models
    years = list(range(start_year, reference_year + 1))
    models_cache = {}
    
    for year in years:
        model_path = models_dir / "slices" / f"{year}.model"
        if model_path.exists():
            try:
                models_cache[year] = Word2Vec.load(str(model_path))
                logger.info(f"  Loaded {year}")
            except Exception as e:
                logger.warning(f"  Failed to load {year}: {e}")
    
    all_results = {}
    
    for topic in topics:
        if topic not in boundary_data or not boundary_data[topic]:
            logger.warning(f"No boundary words for {topic}")
            continue
        
        boundary_words = boundary_data[topic]
        logger.info(f"\n{topic}: {boundary_words}")
        
        # Generate all pairs
        pairs = []
        for i, w1 in enumerate(boundary_words):
            for w2 in boundary_words[i+1:]:
                pairs.append((w1, w2))
        
        if not pairs:
            # If only one word, try with top boundary words
            sample = load_boundary_words(bootstrap_dir, reference_year)
            top_words = sample.get(topic, {})
            if isinstance(top_words, dict):
                top_words = top_words.get("top_boundary_words", [])
                boundary_words = [w for w, _ in top_words[:5]]
                pairs = [(boundary_words[i], boundary_words[j]) 
                        for i in range(len(boundary_words)) 
                        for j in range(i+1, len(boundary_words))]
        
        # Track distance over years
        year_distances = {}
        
        for year in sorted(models_cache.keys()):
            model = models_cache[year]
            pair_dists = []
            
            for w1, w2 in pairs:
                if w1 in model.wv and w2 in model.wv:
                    dist = angular_distance(model.wv[w1], model.wv[w2])
                    pair_dists.append({"pair": f"{w1}-{w2}", "distance": dist})
            
            if pair_dists:
                mean_dist = np.mean([p["distance"] for p in pair_dists])
                year_distances[year] = {
                    "mean_distance": float(mean_dist),
                    "n_pairs": len(pair_dists),
                    "pairs": pair_dists,
                }
        
        # Compute trend
        if year_distances:
            years_list = sorted(year_distances.keys())
            distances = [year_distances[y]["mean_distance"] for y in years_list]
            
            # Linear regression for trend
            if len(years_list) >= 3:
                x = np.array(years_list) - years_list[0]
                y = np.array(distances)
                slope = np.polyfit(x, y, 1)[0]
            else:
                slope = 0.0
            
            early_mean = np.mean(distances[:5]) if len(distances) >= 5 else distances[0]
            late_mean = np.mean(distances[-5:]) if len(distances) >= 5 else distances[-1]
            
            trend_info = {
                "slope": float(slope),
                "early_mean": float(early_mean),
                "late_mean": float(late_mean),
                "change": float(late_mean - early_mean),
                "interpretation": "CONVERGING" if slope < -0.001 else ("DIVERGING" if slope > 0.001 else "STABLE"),
            }
            
            logger.info(f"  Trend: {trend_info['interpretation']} (slope={slope:.6f})")
            logger.info(f"  Early mean: {early_mean:.4f}, Late mean: {late_mean:.4f}")
            
            all_results[topic] = {
                "boundary_words": boundary_words,
                "year_distances": {str(k): v for k, v in year_distances.items()},
                "trend": trend_info,
            }
    
    # Save results
    output_file = output_dir / "backward_analysis.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"\nResults saved to {output_file}")
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Gap prediction analysis (RQ2)")
    parser.add_argument("--bootstrap-dir", type=Path, default=Path("results/bootstrap_v2"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/prediction"))
    parser.add_argument("--topic", type=str, help="Single topic to analyze")
    parser.add_argument("--years", type=str, help="Source years (e.g., '2020-2021')")
    parser.add_argument("--delta", type=int, default=3, help="Years ahead to predict")
    parser.add_argument("--backward", action="store_true", 
                        help="Trace 2024 boundary words backward in time")
    parser.add_argument("--start-year", type=int, default=1999,
                        help="Start year for backward analysis")
    
    args = parser.parse_args()
    
    topics = [args.topic] if args.topic else None
    
    if args.backward:
        run_backward_analysis(
            bootstrap_dir=args.bootstrap_dir,
            models_dir=args.models_dir,
            output_dir=args.output_dir,
            reference_year=2024,
            start_year=args.start_year,
            topics=topics,
        )
    else:
        source_years = None
        if args.years:
            if "-" in args.years:
                start, end = args.years.split("-")
                source_years = list(range(int(start), int(end) + 1))
            else:
                source_years = [int(args.years)]
        
        run_full_prediction_analysis(
            bootstrap_dir=args.bootstrap_dir,
            models_dir=args.models_dir,
            output_dir=args.output_dir,
            topics=topics,
            source_years=source_years,
            delta_years=args.delta,
        )


if __name__ == "__main__":
    main()
