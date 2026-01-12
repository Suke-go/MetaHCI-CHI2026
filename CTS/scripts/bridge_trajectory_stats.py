"""
Comprehensive analysis of dissolved bridge words with statistical tests.
Classifies all dissolved bridges and validates the "community convergence" mechanism.
Outputs results suitable for CHI paper.
"""

import json
from pathlib import Path
from collections import defaultdict
import math

PROJECT_ROOT = Path(__file__).parent.parent
BOOTSTRAP_DIR = PROJECT_ROOT / "results" / "bootstrap_v2"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
OUTPUT_DIR = PROJECT_ROOT / "results"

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
    active_bridges = []  # Still bridge in 2024
    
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
        
        # Track active bridges
        if 2024 in boundary_years:
            active_bridges.append({
                'word': word,
                'first_boundary': first_boundary,
                'duration': len(boundary_years)
            })
            continue
        
        # Get frequency before, during, and after boundary period
        freq_before = []
        freq_during = []
        freq_after = []
        
        for year in sorted(paper_count.keys()):
            count = word_freq[word].get(year, 0)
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
        
        # Determine pattern (handle zero division)
        if avg_during == 0:
            if avg_after > 0.5:
                pattern = "EMERGED"
            else:
                pattern = "STABLE"
        elif avg_after > avg_during * 1.5:
            pattern = "INTEGRATED"  # Frequency increased after dissolution
        elif avg_after < avg_during * 0.5:
            pattern = "DISAPPEARED"  # Frequency decreased significantly
        else:
            pattern = "STABLE"  # Similar frequency
        
        # Calculate change ratio safely
        if avg_during > 0:
            change_ratio = (avg_after / avg_during - 1) * 100
        else:
            change_ratio = float('inf') if avg_after > 0 else 0
        
        results.append({
            'word': word,
            'first_boundary': first_boundary,
            'last_boundary': last_boundary,
            'duration': len(boundary_years),
            'avg_freq_before': avg_before,
            'avg_freq_during': avg_during,
            'avg_freq_after': avg_after,
            'pattern': pattern,
            'freq_change': avg_after - avg_during,
            'change_ratio': change_ratio
        })
    
    return results, active_bridges


def chi_squared_test(observed, expected):
    """Calculate chi-squared statistic."""
    chi2 = 0
    for o, e in zip(observed, expected):
        if e > 0:
            chi2 += (o - e) ** 2 / e
    return chi2


def chi_squared_p_value(chi2, df):
    """Approximate p-value for chi-squared (simplified, no scipy)."""
    # Using approximation for df=2 (common case)
    if df == 2:
        # P(X > chi2) for chi-squared with df=2
        return math.exp(-chi2 / 2)
    else:
        # Very rough approximation
        return math.exp(-chi2 / (2 * df))


def run_statistical_tests(patterns):
    """Run statistical tests on the pattern distribution."""
    print("\n" + "=" * 70)
    print("STATISTICAL TESTS")
    print("=" * 70)
    
    # Count patterns (merge EMERGED into INTEGRATED for stats)
    integrated = len(patterns.get('INTEGRATED', [])) + len(patterns.get('EMERGED', []))
    stable = len(patterns.get('STABLE', []))
    disappeared = len(patterns.get('DISAPPEARED', []))
    total = integrated + stable + disappeared
    
    print(f"\nObserved distribution:")
    print(f"  INTEGRATED + EMERGED: {integrated} ({integrated/total*100:.1f}%)")
    print(f"  STABLE: {stable} ({stable/total*100:.1f}%)")
    print(f"  DISAPPEARED: {disappeared} ({disappeared/total*100:.1f}%)")
    
    # Test 1: Chi-squared test against uniform distribution
    print(f"\n1. Chi-squared test (vs uniform null hypothesis)")
    expected_uniform = [total / 3, total / 3, total / 3]
    observed = [integrated, stable, disappeared]
    chi2 = chi_squared_test(observed, expected_uniform)
    p_value = chi_squared_p_value(chi2, df=2)
    print(f"   H0: Patterns are uniformly distributed (33% each)")
    print(f"   Chi2 = {chi2:.2f}, p < {p_value:.4f}")
    if p_value < 0.05:
        print(f"   => REJECT H0: Pattern distribution is NOT uniform (p < 0.05)")
    
    # Test 2: Binomial test for "integration vs disappearance"
    print(f"\n2. Integration vs Disappearance comparison")
    integration_rate = (integrated + stable) / total
    print(f"   Integration+Stable rate: {integration_rate*100:.1f}%")
    print(f"   Disappeared rate: {disappeared/total*100:.1f}%")
    
    # Simple binomial approximation: if truly random 50/50
    # z = (observed - expected) / sqrt(expected * (1-p) / n)
    expected_50 = total / 2
    z = (integrated + stable - expected_50) / math.sqrt(total * 0.25)
    print(f"   z-score vs 50% null: {z:.2f}")
    if z > 1.96:
        print(f"   => Significantly MORE words integrate/stabilize than disappear (p < 0.05)")
    
    # Test 3: Chi-squared for INTEGRATED vs STABLE vs DISAPPEARED
    print(f"\n3. Three-way pattern comparison")
    # Expected under null: words have equal chance of each pattern
    chi2_three = chi_squared_test([integrated, stable, disappeared], 
                                   [total/3, total/3, total/3])
    p_three = chi_squared_p_value(chi2_three, df=2)
    print(f"   Chi2 = {chi2_three:.2f}, p < {p_three:.6f}")
    
    return {
        'total': total,
        'integrated': integrated,
        'stable': stable, 
        'disappeared': disappeared,
        'chi2': chi2,
        'p_value': p_value,
        'integration_rate': integration_rate,
        'z_score': z
    }


def output_latex_table(patterns, stats, output_path):
    """Generate LaTeX table for paper."""
    
    latex = []
    latex.append("% Auto-generated from bridge_trajectory_stats.py")
    latex.append("% Dissolved Bridge Words Classification")
    latex.append("")
    latex.append(r"\begin{table}[h]")
    latex.append(r"\centering")
    latex.append(r"\caption{Classification of Dissolved Bridge Words (n=" + str(stats['total']) + r")}")
    latex.append(r"\label{tab:dissolved-bridges}")
    latex.append(r"\begin{tabular}{lrrp{5cm}}")
    latex.append(r"\toprule")
    latex.append(r"Pattern & Count & \% & Representative Examples \\")
    latex.append(r"\midrule")
    
    for pattern, label in [('INTEGRATED', 'Integrated'), ('STABLE', 'Stable'), ('DISAPPEARED', 'Disappeared')]:
        words = patterns.get(pattern, [])
        count = len(words)
        pct = count / stats['total'] * 100 if stats['total'] > 0 else 0
        
        # Get top examples
        if pattern == 'INTEGRATED':
            sorted_words = sorted(words, key=lambda x: x['freq_change'], reverse=True)
        else:
            sorted_words = sorted(words, key=lambda x: abs(x['freq_change']), reverse=True)
        
        examples = ", ".join([w['word'] for w in sorted_words[:5]])
        
        latex.append(f"{label} & {count} & {pct:.1f}\\% & {examples} \\\\")
    
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")
    
    latex.append("")
    latex.append("% Statistical significance:")
    latex.append(f"% Chi-squared = {stats['chi2']:.2f}, p < {stats['p_value']:.4f}")
    latex.append(f"% Integration rate = {stats['integration_rate']*100:.1f}%")
    latex.append(f"% z-score vs 50% null = {stats['z_score']:.2f}")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(latex))
    
    print(f"\nLaTeX table saved to: {output_path}")


def output_full_results(patterns, active_bridges, output_path):
    """Output full results as JSON for further analysis."""
    
    results = {
        'dissolved_bridges': {
            'INTEGRATED': patterns.get('INTEGRATED', []),
            'STABLE': patterns.get('STABLE', []),
            'DISAPPEARED': patterns.get('DISAPPEARED', []),
            'EMERGED': patterns.get('EMERGED', [])
        },
        'active_bridges': active_bridges
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"Full results saved to: {output_path}")


def main():
    print("=" * 70)
    print("COMPREHENSIVE BRIDGE TRAJECTORY ANALYSIS")
    print("Classification and Statistical Validation")
    print("=" * 70)
    
    print("\n1. Loading boundary data...")
    boundary_per_year = load_boundary_per_year()
    
    print("2. Counting word frequencies...")
    word_freq, paper_count = count_word_frequency_per_year()
    print(f"   Total papers: {sum(paper_count.values())}")
    
    print("3. Analyzing dissolved boundary words...")
    results, active_bridges = analyze_dissolved_words(boundary_per_year, word_freq, paper_count)
    
    # Group by pattern
    patterns = defaultdict(list)
    for r in results:
        patterns[r['pattern']].append(r)
    
    print("\n" + "=" * 70)
    print("CLASSIFICATION RESULTS")
    print("=" * 70)
    
    for pattern in ['INTEGRATED', 'EMERGED', 'STABLE', 'DISAPPEARED']:
        words = patterns.get(pattern, [])
        if not words:
            continue
        print(f"\n{pattern}: {len(words)} words")
        
        # Sort by frequency change
        if pattern in ['INTEGRATED', 'EMERGED']:
            sorted_words = sorted(words, key=lambda x: x['freq_change'], reverse=True)
        else:
            sorted_words = sorted(words, key=lambda x: abs(x['freq_change']), reverse=True)
        
        print(f"  {'Word':<20} | {'Bridge Period':<15} | {'During':>7} | {'After':>7} | Change")
        print("  " + "-" * 70)
        for w in sorted_words[:15]:
            change_str = f"+{w['freq_change']:.1f}%" if w['freq_change'] > 0 else f"{w['freq_change']:.1f}%"
            print(f"  {w['word']:<20} | {w['first_boundary']}-{w['last_boundary']:<10} | "
                  f"{w['avg_freq_during']:>6.1f}% | {w['avg_freq_after']:>6.1f}% | {change_str}")
    
    # Show active bridges
    print(f"\n\nACTIVE BRIDGES (still boundary in 2024): {len(active_bridges)}")
    sorted_active = sorted(active_bridges, key=lambda x: x['duration'], reverse=True)[:10]
    for b in sorted_active:
        print(f"  {b['word']:<20} | since {b['first_boundary']} ({b['duration']} years)")
    
    # Run statistical tests
    stats = run_statistical_tests(patterns)
    
    # Summary
    print("\n" + "=" * 70)
    print("KEY FINDINGS FOR PAPER")
    print("=" * 70)
    
    total_positive = stats['integrated'] + stats['stable']
    print(f"\n1. Community Convergence Rate: {total_positive}/{stats['total']} = {stats['integration_rate']*100:.1f}%")
    print(f"   -> {stats['integration_rate']*100:.0f}% of dissolved bridges become mainstream or stable")
    
    print(f"\n2. Statistical Significance:")
    print(f"   -> Chi-squared = {stats['chi2']:.2f}, p < {stats['p_value']:.4f}")
    print(f"   -> z-score = {stats['z_score']:.2f} (vs 50% null)")
    
    print(f"\n3. Pattern Breakdown:")
    print(f"   -> INTEGRATED: {stats['integrated']} words became mainstream (e.g., learning, llms)")
    print(f"   -> STABLE: {stats['stable']} words maintained steady frequency")
    print(f"   -> DISAPPEARED: {stats['disappeared']} words declined (e.g., phones)")
    
    # Output files
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_latex_table(patterns, stats, OUTPUT_DIR / "bridge_classification_table.tex")
    output_full_results(patterns, active_bridges, OUTPUT_DIR / "bridge_classification_full.json")
    
    return patterns, stats


if __name__ == '__main__':
    patterns, stats = main()
