"""
Analyze what happens to dissolved boundary words:
- Do they become high-frequency (integrated into mainstream)?
- Or do they just disappear?

This provides more interpretable evidence for mechanism understanding.
"""

import json
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).parent.parent
BOOTSTRAP_DIR = PROJECT_ROOT / "results" / "bootstrap_v2"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"

YEARS = list(range(1999, 2025))


def load_boundary_per_year():
    """Load boundary words with support per year."""
    boundary_per_year = {}
    
    for year in YEARS:
        path = BOOTSTRAP_DIR / f"bootstrap_stability_{year}.json"
        if not path.exists():
            continue
            
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        all_boundaries = {}
        for cluster_name, cluster_data in data.items():
            gap_stability = cluster_data.get('gap_stability', {})
            top_boundaries = gap_stability.get('top_boundary_words', [])
            
            for word, support in top_boundaries:
                clean = word.strip('.,;:()')
                if len(clean) > 2:
                    if clean not in all_boundaries:
                        all_boundaries[clean] = support
                    else:
                        all_boundaries[clean] = max(all_boundaries[clean], support)
        
        boundary_per_year[year] = all_boundaries
    
    return boundary_per_year


def count_word_frequency_per_year():
    """Count how often each word appears in papers per year."""
    word_freq = defaultdict(lambda: defaultdict(int))
    paper_count = defaultdict(int)
    
    for year in YEARS:
        path = CORPUS_DIR / f"{year}.txt"
        
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    text = line.strip().lower()
                    if not text:
                        continue
                    
                    paper_count[year] += 1
                    
                    words = set()
                    for w in text.split():
                        clean = w.strip('.,;:()')
                        if len(clean) > 2:
                            words.add(clean)
                    
                    for word in words:
                        word_freq[word][year] += 1
    
    return word_freq, paper_count


def analyze_dissolved_words(boundary_per_year, word_freq, paper_count):
    """Analyze what happens to dissolved boundary words."""
    
    # Find dissolved words (was boundary, no longer boundary in 2024)
    all_words = set()
    for year, boundaries in boundary_per_year.items():
        all_words.update(boundaries.keys())
    
    results = []
    
    for word in all_words:
        # Find boundary years
        boundary_years = []
        for year in sorted(boundary_per_year.keys()):
            if boundary_per_year[year].get(word, 0) >= 0.20:
                boundary_years.append(year)
        
        if not boundary_years:
            continue
        
        first_boundary = min(boundary_years)
        last_boundary = max(boundary_years)
        
        # Skip if still boundary in 2024
        if 2024 in boundary_years:
            continue
        
        # Get frequency before, during, and after boundary period
        freq_before = []
        freq_during = []
        freq_after = []
        
        for year in sorted(word_freq[word].keys()):
            count = word_freq[word][year]
            total = paper_count.get(year, 1)
            rate = count / total * 100  # papers mentioning this word (%)
            
            if year < first_boundary:
                freq_before.append(rate)
            elif year <= last_boundary:
                freq_during.append(rate)
            else:
                freq_after.append(rate)
        
        avg_before = sum(freq_before) / len(freq_before) if freq_before else 0
        avg_during = sum(freq_during) / len(freq_during) if freq_during else 0
        avg_after = sum(freq_after) / len(freq_after) if freq_after else 0
        
        # Determine pattern
        if avg_after > avg_during * 1.5:
            pattern = "INTEGRATED"  # Frequency increased after dissolution
        elif avg_after < avg_during * 0.5:
            pattern = "DISAPPEARED"  # Frequency decreased significantly
        else:
            pattern = "STABLE"  # Similar frequency
        
        results.append({
            'word': word,
            'first_boundary': first_boundary,
            'last_boundary': last_boundary,
            'duration': len(boundary_years),
            'avg_freq_before': avg_before,
            'avg_freq_during': avg_during,
            'avg_freq_after': avg_after,
            'pattern': pattern,
            'freq_change': avg_after - avg_during
        })
    
    return results


def main():
    print("=" * 70)
    print("Dissolved Boundary Words Analysis: Integration vs Disappearance")
    print("=" * 70)
    
    print("\n1. Loading boundary data...")
    boundary_per_year = load_boundary_per_year()
    
    print("2. Counting word frequencies...")
    word_freq, paper_count = count_word_frequency_per_year()
    print(f"   Total papers: {sum(paper_count.values())}")
    
    print("3. Analyzing dissolved boundary words...")
    results = analyze_dissolved_words(boundary_per_year, word_freq, paper_count)
    
    # Group by pattern
    patterns = defaultdict(list)
    for r in results:
        patterns[r['pattern']].append(r)
    
    print("\n" + "=" * 70)
    print("RESULTS: What happens when a boundary word dissolves?")
    print("=" * 70)
    
    for pattern in ['INTEGRATED', 'STABLE', 'DISAPPEARED']:
        words = patterns[pattern]
        print(f"\n{pattern}: {len(words)} words")
        
        # Sort by frequency change
        if pattern == 'INTEGRATED':
            sorted_words = sorted(words, key=lambda x: x['freq_change'], reverse=True)
        else:
            sorted_words = sorted(words, key=lambda x: abs(x['freq_change']), reverse=True)
        
        for w in sorted_words[:10]:
            print(f"  {w['word']:20s} | boundary: {w['first_boundary']}-{w['last_boundary']} | "
                  f"freq: {w['avg_freq_during']:.1f}% → {w['avg_freq_after']:.1f}% ({w['pattern']})")
    
    # Summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    total = len(results)
    integrated = len(patterns['INTEGRATED'])
    stable = len(patterns['STABLE'])
    disappeared = len(patterns['DISAPPEARED'])
    
    print(f"Total dissolved boundary words: {total}")
    print(f"  INTEGRATED (freq increased 50%+): {integrated} ({integrated/total*100:.0f}%)")
    print(f"  STABLE (freq similar): {stable} ({stable/total*100:.0f}%)")
    print(f"  DISAPPEARED (freq decreased 50%+): {disappeared} ({disappeared/total*100:.0f}%)")
    
    if integrated + stable > disappeared:
        print("\n→ Most dissolved bridges become mainstream (integrated or stable),")
        print("  supporting the 'community convergence' mechanism.")
    
    return patterns


if __name__ == '__main__':
    main()
