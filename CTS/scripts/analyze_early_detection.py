"""
Analyze Bridge Pair Early Detection and Lifecycle

This script analyzes:
1. When bridge pairs first appear vs when research area becomes frequent
2. Bridge lifecycle phases (emergence → establishment → dissolution)
3. Mechanism of community convergence

Uses the temporal_fusion_pairs.csv and bootstrap_stability files.
"""

import json
from pathlib import Path
from collections import defaultdict
import csv

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
BOOTSTRAP_DIR = PROJECT_ROOT / "results" / "bootstrap_v2"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
OUTPUT_DIR = PROJECT_ROOT / "results" / "early_detection"
TEMPORAL_FUSION_CSV = PROJECT_ROOT / "results" / "temporal_fusion_pairs.csv"

# Years to analyze
YEARS = list(range(1999, 2025))


def load_boundary_words_per_year():
    """Load boundary words from bootstrap stability files for all years."""
    boundary_per_year = {}
    
    for year in YEARS:
        path = BOOTSTRAP_DIR / f"bootstrap_stability_{year}.json"
        if not path.exists():
            continue
            
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Collect all boundary words across clusters
        all_boundaries = {}
        for cluster_name, cluster_data in data.items():
            gap_stability = cluster_data.get('gap_stability', {})
            top_boundaries = gap_stability.get('top_boundary_words', [])
            
            for word, support in top_boundaries:
                # Clean word
                clean = word.strip('.,;:()')
                if len(clean) > 2:
                    if clean not in all_boundaries:
                        all_boundaries[clean] = support
                    else:
                        all_boundaries[clean] = max(all_boundaries[clean], support)
        
        boundary_per_year[year] = all_boundaries
    
    return boundary_per_year


def load_temporal_fusion_pairs():
    """Load temporal fusion pairs data."""
    pairs = []
    with open(TEMPORAL_FUSION_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pairs.append({
                'term1': row['term1'],
                'term2': row['term2'],
                'semantic_similarity': float(row['semantic_similarity']),
                'past_cooccurrence': int(row['past_cooccurrence']),
                'future_cooccurrence': int(row['future_cooccurrence']),
                'delta': int(row['delta']),
                'fusion_type': row['fusion_type']
            })
    return pairs


def load_paper_counts_per_year():
    """Count papers per year containing specific terms."""
    term_counts = defaultdict(lambda: defaultdict(int))
    
    for year in YEARS:
        # Try different corpus file patterns
        paths = [
            CORPUS_DIR / f"chi_{year}.jsonl",
            CORPUS_DIR / f"all_{year}.jsonl",
            CORPUS_DIR / f"corpus_{year}.jsonl"
        ]
        
        for path in paths:
            if path.exists():
                with open(path, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            paper = json.loads(line.strip())
                            text = ""
                            if 'title' in paper:
                                text += paper['title'].lower() + " "
                            if 'abstract' in paper:
                                text += paper['abstract'].lower()
                            
                            # Count term occurrences
                            words = set(text.split())
                            for word in words:
                                clean = word.strip('.,;:()')
                                if len(clean) > 2:
                                    term_counts[clean][year] += 1
                        except json.JSONDecodeError:
                            continue
                break
    
    return term_counts


def analyze_early_detection(boundary_per_year, fusion_pairs):
    """Analyze early detection capability for fusion pairs."""
    results = []
    
    for pair in fusion_pairs:
        t1, t2 = pair['term1'], pair['term2']
        
        # Find first year each term appears as boundary
        first_boundary_year = {}
        for term in [t1, t2]:
            for year in sorted(boundary_per_year.keys()):
                boundaries = boundary_per_year[year]
                if term in boundaries and boundaries[term] >= 0.20:
                    first_boundary_year[term] = year
                    break
        
        results.append({
            'term1': t1,
            'term2': t2,
            'fusion_type': pair['fusion_type'],
            'semantic_similarity': pair['semantic_similarity'],
            'past_cooccurrence': pair['past_cooccurrence'],
            'future_cooccurrence': pair['future_cooccurrence'],
            'first_boundary_t1': first_boundary_year.get(t1),
            'first_boundary_t2': first_boundary_year.get(t2),
        })
    
    return results


def analyze_lifecycle(boundary_per_year):
    """Analyze lifecycle patterns of boundary words."""
    lifecycle = {}
    
    # Collect all boundary words
    all_words = set()
    for year, boundaries in boundary_per_year.items():
        all_words.update(boundaries.keys())
    
    for word in all_words:
        active_years = []
        support_trajectory = []
        
        for year in sorted(boundary_per_year.keys()):
            support = boundary_per_year[year].get(word, 0)
            support_trajectory.append((year, support))
            if support >= 0.20:
                active_years.append(year)
        
        if active_years:
            lifecycle[word] = {
                'first_year': min(active_years),
                'last_year': max(active_years),
                'duration': len(active_years),
                'max_support': max(support_trajectory, key=lambda x: x[1])[1],
                'trajectory': support_trajectory
            }
    
    return lifecycle


def categorize_lifecycle(lifecycle):
    """Categorize bridges by lifecycle pattern."""
    categories = {
        'emerging': [],  # First appeared 2020+
        'established': [],  # Active 5+ years, still active
        'dissolved': [],  # Was active, not active in 2024
        'persistent': [],  # Active 10+ years
    }
    
    for word, lc in lifecycle.items():
        if lc['first_year'] >= 2020:
            categories['emerging'].append((word, lc))
        elif lc['duration'] >= 10:
            categories['persistent'].append((word, lc))
        elif lc['duration'] >= 5 and lc['last_year'] >= 2021:
            categories['established'].append((word, lc))
        elif lc['last_year'] < 2020:
            categories['dissolved'].append((word, lc))
    
    return categories


def main():
    """Main entry point."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Early Detection and Lifecycle Analysis")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading boundary words per year...")
    boundary_per_year = load_boundary_words_per_year()
    print(f"   Loaded boundary data for {len(boundary_per_year)} years")
    
    print("\n2. Loading temporal fusion pairs...")
    fusion_pairs = load_temporal_fusion_pairs()
    print(f"   Loaded {len(fusion_pairs)} fusion pairs")
    
    # Analyze lifecycle
    print("\n3. Analyzing boundary word lifecycle...")
    lifecycle = analyze_lifecycle(boundary_per_year)
    print(f"   Found {len(lifecycle)} unique boundary words with active periods")
    
    # Categorize
    categories = categorize_lifecycle(lifecycle)
    
    print("\n" + "=" * 60)
    print("LIFECYCLE CATEGORIES")
    print("=" * 60)
    
    for cat, words in categories.items():
        print(f"\n{cat.upper()}: {len(words)} boundary words")
        sorted_words = sorted(words, key=lambda x: x[1]['max_support'], reverse=True)
        for word, lc in sorted_words[:5]:
            print(f"  {word}: {lc['first_year']}-{lc['last_year']}, duration={lc['duration']}, max_support={lc['max_support']:.2f}")
    
    # Early detection analysis
    print("\n4. Analyzing early detection for fusion pairs...")
    early_results = analyze_early_detection(boundary_per_year, fusion_pairs)
    
    # Summary statistics
    summary = {
        'total_boundary_words': len(lifecycle),
        'lifecycle_categories': {cat: len(words) for cat, words in categories.items()},
        'average_duration_years': sum(lc['duration'] for lc in lifecycle.values()) / len(lifecycle) if lifecycle else 0,
        'example_emerging': [
            {'word': w, 'first_year': lc['first_year'], 'max_support': lc['max_support']}
            for w, lc in sorted(categories['emerging'], key=lambda x: x[1]['max_support'], reverse=True)[:10]
        ],
        'example_dissolved': [
            {'word': w, 'first_year': lc['first_year'], 'last_year': lc['last_year']}
            for w, lc in sorted(categories['dissolved'], key=lambda x: x[1]['max_support'], reverse=True)[:10]
        ],
        'example_established': [
            {'word': w, 'duration': lc['duration'], 'max_support': lc['max_support']}
            for w, lc in sorted(categories['established'], key=lambda x: x[1]['duration'], reverse=True)[:10]
        ],
    }
    
    # Save summary
    summary_path = OUTPUT_DIR / "lifecycle_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {summary_path}")
    
    # Save lifecycle data
    lifecycle_path = OUTPUT_DIR / "boundary_lifecycle.csv"
    with open(lifecycle_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['word', 'first_year', 'last_year', 'duration', 'max_support'])
        for word, lc in sorted(lifecycle.items(), key=lambda x: x[1]['max_support'], reverse=True):
            writer.writerow([word, lc['first_year'], lc['last_year'], lc['duration'], f"{lc['max_support']:.3f}"])
    print(f"Saved lifecycle data to {lifecycle_path}")
    
    # Save early detection results
    early_path = OUTPUT_DIR / "early_detection_results.csv"
    with open(early_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['term1', 'term2', 'fusion_type', 'semantic_similarity', 
                        'past_cooc', 'future_cooc', 'first_boundary_t1', 'first_boundary_t2'])
        for r in early_results:
            writer.writerow([
                r['term1'], r['term2'], r['fusion_type'], r['semantic_similarity'],
                r['past_cooccurrence'], r['future_cooccurrence'],
                r['first_boundary_t1'], r['first_boundary_t2']
            ])
    print(f"Saved early detection results to {early_path}")
    
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    print(f"Total unique boundary words: {summary['total_boundary_words']}")
    print(f"Average duration: {summary['average_duration_years']:.1f} years")
    print(f"Emerging (2020+): {summary['lifecycle_categories']['emerging']}")
    print(f"Established (5+ years): {summary['lifecycle_categories']['established']}")
    print(f"Dissolved: {summary['lifecycle_categories']['dissolved']}")
    print(f"Persistent (10+ years): {summary['lifecycle_categories']['persistent']}")
    
    return summary


if __name__ == '__main__':
    main()
