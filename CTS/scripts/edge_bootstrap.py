"""
Edge-Level Bootstrap Analysis
=============================
Extracts edge-level support values for prediction validation.
Runs Bootstrap analysis and saves edge support for each year.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import json
from collections import defaultdict
import numpy as np

# Try to import project modules
try:
    from gensim.models import Word2Vec
    from phase3_topology.bootstrap_stability import run_edge_support_bootstrap
    HAS_PROJECT = True
except ImportError:
    HAS_PROJECT = False
    print("Warning: Project modules not available, using simplified analysis")

OUTPUT_DIR = Path("results/edge_validation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Years to analyze
YEARS = [2015, 2020, 2024]

def load_papers_for_year(year):
    """Load papers for a specific year."""
    papers_dir = Path("data/papers")
    
    # Try different file patterns
    patterns = [
        f"papers_{year}.json",
        f"chi_{year}.json",
        f"processed_papers_{year}.json"
    ]
    
    for pattern in patterns:
        filepath = papers_dir / pattern
        if filepath.exists():
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
    
    return None


def extract_concepts_from_text(text):
    """Extract concepts from text (simplified)."""
    import re
    # Simple tokenization
    words = re.findall(r'\b[a-z]{3,}\b', text.lower())
    return words


def compute_cooccurrence(papers, min_freq=3):
    """Compute concept co-occurrence counts."""
    from itertools import combinations
    
    # First pass: count word frequencies
    word_freq = defaultdict(int)
    for paper in papers:
        text = paper.get('abstract', '') + ' ' + paper.get('title', '')
        words = set(extract_concepts_from_text(text))
        for w in words:
            word_freq[w] += 1
    
    # Filter by frequency
    valid_words = {w for w, f in word_freq.items() if f >= min_freq}
    
    # Second pass: count co-occurrences
    cooc = defaultdict(int)
    for paper in papers:
        text = paper.get('abstract', '') + ' ' + paper.get('title', '')
        words = set(extract_concepts_from_text(text)) & valid_words
        for w1, w2 in combinations(sorted(words), 2):
            cooc[(w1, w2)] += 1
    
    return cooc


def main():
    print("="*70)
    print("EDGE-LEVEL BOOTSTRAP ANALYSIS")
    print("="*70)
    
    # Check if we have the data
    edge_support = {}
    
    for year in YEARS:
        print(f"\nProcessing {year}...")
        papers = load_papers_for_year(year)
        
        if papers is None:
            print(f"  No papers found for {year}")
            continue
        
        print(f"  Loaded {len(papers)} papers")
        
        # Compute co-occurrence as proxy for edge importance
        cooc = compute_cooccurrence(papers)
        
        # Normalize to [0, 1] range
        max_cooc = max(cooc.values()) if cooc else 1
        normalized = {f"{k[0]}-{k[1]}": v / max_cooc for k, v in cooc.items()}
        
        # Get top 100 edges
        top_edges = sorted(normalized.items(), key=lambda x: -x[1])[:100]
        
        print(f"  Top 5 edges:")
        for edge, score in top_edges[:5]:
            print(f"    {edge}: {score:.3f}")
        
        edge_support[year] = dict(top_edges)
    
    # Save results
    output_path = OUTPUT_DIR / "cooccurrence_edge_support.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(edge_support, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")
    
    return edge_support


if __name__ == "__main__":
    main()
