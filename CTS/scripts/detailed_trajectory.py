"""
Detailed trajectory analysis for key boundary words.
Shows year-by-year frequency and bridge status.
"""

import json
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).parent.parent
BOOTSTRAP_DIR = PROJECT_ROOT / "results" / "bootstrap_v2"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
YEARS = list(range(1999, 2025))


def load_boundary_per_year():
    boundary_per_year = {}
    for year in YEARS:
        path = BOOTSTRAP_DIR / f"bootstrap_stability_{year}.json"
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        all_boundaries = {}
        for cluster_name, cluster_data in data.items():
            gap_stability = cluster_data.get("gap_stability", {})
            top_boundaries = gap_stability.get("top_boundary_words", [])
            for word, support in top_boundaries:
                clean = word.strip(".,;:()")
                if len(clean) > 2:
                    if clean not in all_boundaries:
                        all_boundaries[clean] = support
                    else:
                        all_boundaries[clean] = max(all_boundaries[clean], support)
        boundary_per_year[year] = all_boundaries
    return boundary_per_year


def count_word_frequency():
    word_freq = defaultdict(lambda: defaultdict(int))
    paper_count = defaultdict(int)
    for year in YEARS:
        path = CORPUS_DIR / f"{year}.txt"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    text = line.strip().lower()
                    if not text:
                        continue
                    paper_count[year] += 1
                    words = set(
                        w.strip(".,;:()")
                        for w in text.split()
                        if len(w.strip(".,;:()")) > 2
                    )
                    for word in words:
                        word_freq[word][year] += 1
    return word_freq, paper_count


def main():
    print("Loading data...")
    boundary_per_year = load_boundary_per_year()
    word_freq, paper_count = count_word_frequency()
    
    # Key examples to analyze in detail
    examples = [
        ("learning", "INTEGRATED - ML bridged HCI, now mainstream"),
        ("llms", "INTEGRATED - LLMs emerged as bridge 2019, now pervasive"),
        ("assistants", "INTEGRATED - Voice assistants bridged, now standard"),
        ("visualization", "STABLE - Long-term bridge concept"),
        ("phones", "DISAPPEARED - Mobile became assumed"),
        ("gestures", "DISSOLVED - Touch gestures became standard"),
        ("crowdsourcing", "STABLE - Specific methodology"),
        ("privacy", "Check trajectory"),
    ]
    
    print("\n" + "=" * 80)
    print("DETAILED TRAJECTORY ANALYSIS")
    print("=" * 80)
    
    for word, description in examples:
        print(f"\n{'='*80}")
        print(f"WORD: {word.upper()}")
        print(f"Description: {description}")
        print("=" * 80)
        
        # Find boundary years
        boundary_years = [
            y
            for y in sorted(boundary_per_year.keys())
            if boundary_per_year[y].get(word, 0) >= 0.20
        ]
        
        if boundary_years:
            print(f"Bridge period: {min(boundary_years)} - {max(boundary_years)}")
            print(f"Duration: {len(boundary_years)} years")
        else:
            print("Not a significant bridge (support < 0.20)")
            continue
        
        # Print trajectory
        print(f"\n{'Year':>6} | {'Papers':>7} | {'Mentions':>8} | {'Rate':>7} | Bridge")
        print("-" * 55)
        
        prev_rate = None
        for year in range(1999, 2025):
            if year not in paper_count:
                continue
            mentions = word_freq[word].get(year, 0)
            total = paper_count[year]
            pct = mentions / total * 100 if total > 0 else 0
            is_bridge = "YES" if year in boundary_years else ""
            
            # Trend indicator
            if prev_rate is not None:
                if pct > prev_rate * 1.2:
                    trend = "↑"
                elif pct < prev_rate * 0.8:
                    trend = "↓"
                else:
                    trend = "="
            else:
                trend = ""
            
            print(f"{year:>6} | {total:>7} | {mentions:>8} | {pct:>5.1f}% {trend} | {is_bridge}")
            prev_rate = pct
        
        # Summary
        first_bridge = min(boundary_years)
        last_bridge = max(boundary_years)
        
        # Calculate before/during/after averages
        rates_before = []
        rates_during = []
        rates_after = []
        
        for year in paper_count.keys():
            mentions = word_freq[word].get(year, 0)
            total = paper_count[year]
            rate = mentions / total * 100 if total > 0 else 0
            
            if year < first_bridge:
                rates_before.append(rate)
            elif year <= last_bridge:
                rates_during.append(rate)
            else:
                rates_after.append(rate)
        
        avg_before = sum(rates_before) / len(rates_before) if rates_before else 0
        avg_during = sum(rates_during) / len(rates_during) if rates_during else 0
        avg_after = sum(rates_after) / len(rates_after) if rates_after else 0
        
        print(f"\nSummary:")
        print(f"  Before bridge ({min(paper_count.keys())}-{first_bridge-1}): {avg_before:.1f}%")
        print(f"  During bridge ({first_bridge}-{last_bridge}): {avg_during:.1f}%")
        print(f"  After bridge ({last_bridge+1}-2024): {avg_after:.1f}%")
        
        # Handle edge cases where avg_during is 0
        if avg_during == 0:
            if avg_after > 0:
                print(f"  → EMERGED: New concept with {avg_after:.1f}% frequency after bridge period")
            else:
                print(f"  → NO DATA: No significant mentions")
        elif avg_after > avg_during * 1.5:
            print(f"  → INTEGRATED: Frequency increased {(avg_after/avg_during-1)*100:.0f}% after dissolution")
        elif avg_after < avg_during * 0.5:
            print(f"  → DISAPPEARED: Frequency decreased {(1-avg_after/avg_during)*100:.0f}% after dissolution")
        else:
            print(f"  → STABLE: Similar frequency maintained")


if __name__ == "__main__":
    main()
