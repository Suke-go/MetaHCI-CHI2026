"""Track the persistence of research gaps over time.

This script:
1. Iterates through a range of years (e.g., 2015-2024).
2. For each year, extracts top H1 gaps using `identify_gaps.py` logic.
3. Tracks the occurrence of specific boundary word pairs.
4. Outputs "Resistant Gaps": holes that have persisted for multiple years.

Usage:
    python -m src.phase3_topology.track_gaps --start-year 2015 --end-year 2024
"""

import argparse
import logging
from collections import defaultdict
from pathlib import Path

from gensim.models import Word2Vec
from src.phase3_topology.compute_features import DEFAULT_TOPIC_SEEDS, expand_topic_cluster
from src.phase3_topology.identify_gaps import extract_gap_words

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def track_persistent_gaps(
    models_dir: Path,
    start_year: int,
    end_year: int,
    min_persistence: int = 3,
):
    """Track gaps that persist over multiple years."""
    
    # Storage for gap history: topic -> pair_key -> list of years
    gap_history = defaultdict(lambda: defaultdict(list))
    
    # Load Compass for consistent topic expansion
    compass_path = models_dir / "compass.model"
    if not compass_path.exists():
        logger.error("Compass model not found")
        return
    compass = Word2Vec.load(str(compass_path))
    
    # 1. Iterate through years
    for year in range(start_year, end_year + 1):
        logger.info(f"Scanning year {year}...")
        
        slice_path = models_dir / "slices" / f"{year}.model"
        if not slice_path.exists():
            continue
            
        model = Word2Vec.load(str(slice_path))
        
        for topic, seeds in DEFAULT_TOPIC_SEEDS.items():
            # Expand topic (using compass for consistency across years would be ideal, 
            # but we want year-specific vocabulary relevance, so expanding with compass is good for consistency of search space)
            cluster = expand_topic_cluster(seeds, compass, topn=40)
            
            # Extract top 5 gaps to cast a wider net
            gaps = extract_gap_words(cluster, model, top_k=5)
            
            for gap in gaps:
                boundary = gap['boundary_words']
                if len(boundary) < 2:
                    continue
                
                # Create a sorted tuple key (order doesn't matter for H1 boundary)
                # We typically take the two most prominent words in the cycle
                key = tuple(sorted(boundary[:2])) 
                gap_history[topic][key].append(year)

    # 2. Filter and Report
    print("\n" + "="*60)
    print(f"RESISTANT RESEARCH GAPS ({start_year}-{end_year})")
    print("="*60)
    print(f"Showing gaps that persisted for at least {min_persistence} years.\n")
    
    for topic in sorted(gap_history.keys()):
        topic_gaps = gap_history[topic]
        
        # Filter by persistence
        persistent_gaps = [
            (pair, years) 
            for pair, years in topic_gaps.items() 
            if len(years) >= min_persistence
        ]
        
        if not persistent_gaps:
            continue
            
        print(f"Topic: {topic.upper()}")
        
        # Sort by number of years present (descending), then by latest year
        persistent_gaps.sort(key=lambda x: (len(x[1]), x[1][-1]), reverse=True)
        
        for pair, years in persistent_gaps:
            years_str = f"{years[0]}-{years[-1]}" if years[-1] == years[0] + len(years) - 1 else str(years)
            print(f"  Gap: {pair} | Duration: {len(years)} years ({years_str})")
            
        print("")


def main():
    parser = argparse.ArgumentParser(description="Track persistent research gaps")
    parser.add_argument("--start-year", type=int, default=2015, help="Start year")
    parser.add_argument("--end-year", type=int, default=2024, help="End year")
    parser.add_argument("--models", type=Path, default=Path("models"), help="Models directory")
    
    args = parser.parse_args()
    
    track_persistent_gaps(args.models, args.start_year, args.end_year)


if __name__ == "__main__":
    main()
