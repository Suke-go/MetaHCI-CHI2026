"""
Find concept pairs that satisfy "hidden fusion" criteria:
1. High semantic similarity (Word2Vec embedding)
2. Low co-occurrence in PAST window (e.g., 2015-2019)
3. Increased co-occurrence in FUTURE window (e.g., 2020-2024)

These represent concept fusions that semantic embeddings could predict
but co-occurrence-based methods could not detect early.
"""

import json
from pathlib import Path
from gensim.models import Word2Vec
import numpy as np
from collections import defaultdict
from itertools import combinations
import csv

# Configuration
PAST_WINDOW = (2015, 2019)     # "Past" window: low co-occurrence here
FUTURE_WINDOW = (2020, 2024)   # "Future" window: fusion happened here
SEMANTIC_MODEL_YEAR = 2019     # Use embedding from end of past window
MIN_SEMANTIC_SIM = 0.35        # Minimum semantic similarity threshold
MAX_PAST_COOC = 2              # Maximum co-occurrence allowed in past
MIN_FUTURE_COOC = 3            # Minimum co-occurrence required in future
MIN_PAPERS_PER_TERM = 3        # Minimum papers mentioning each term

# Stopwords to exclude (expanded list including academic filler words)
STOPWORDS = {
    # Basic English stopwords
    'a', 'an', 'the', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from',
    'and', 'or', 'but', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
    'may', 'might', 'must', 'shall', 'can', 'this', 'that', 'these', 'those',
    'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
    'my', 'your', 'his', 'its', 'our', 'their', 'what', 'which', 'who', 'whom',
    'when', 'where', 'why', 'how', 'all', 'each', 'every', 'both', 'few', 'more',
    'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same',
    'so', 'than', 'too', 'very', 'just', 'about', 'above', 'after', 'again',
    'against', 'also', 'as', 'before', 'between', 'into', 'through', 'during',
    'under', 'over', 'up', 'down', 'out', 'off', 'once', 'then', 'here', 'there',
    'if', 'while', 'any', 'yet', 'now', 'like', 'new', 'first', 'well', 'even',
    # Academic filler words
    'use', 'used', 'using', 'users', 'user', 'study', 'paper', 'research',
    'findings', 'results', 'work', 'approach', 'method', 'methods', 'based',
    'two', 'one', 'three', 'many', 'however', 'thus', 'therefore', 'presents',
    'show', 'shows', 'shown', 'found', 'provide', 'provides', 'including',
    'different', 'understand', 'understanding', 'exploring', 'explore',
    'details:', '(e.g.,', 'e.g.,', 'i.e.,', 'etc.', 'e.g.', 'i.e.', 'via',
    'designing', 'designed', 'design', 'developed', 'propose', 'proposed',
    'our', 'their', 'current', 'previous', 'existing', 'potential', 'conducted',
    # Additional academic fillers
    'present', 'presented', 'describe', 'described', 'demonstrate', 'demonstrated',
    'report', 'reported', 'discuss', 'discussed', 'analyze', 'analyzed', 'analysis',
    'evaluate', 'evaluated', 'evaluation', 'examine', 'examined', 'investigate',
    'investigated', 'develop', 'developed', 'enable', 'enabled', 'allow', 'allowed',
    'introduce', 'introduced', 'contribution', 'contributions', 'novel', 'state',
    'art', 'real', 'world', 'real-world', 'prior', 'related', 'existing', 'common',
    'various', 'specific', 'particularly', 'especially', 'significantly', 'further',
    'additional', 'given', 'given', 'particular', 'general', 'overall', 'main',
    'key', 'important', 'significant', 'major', 'primary', 'initial', 'final',
    'example', 'examples', 'case', 'cases', 'type', 'types', 'form', 'forms',
    'level', 'levels', 'part', 'parts', 'set', 'sets', 'number', 'numbers',
    'way', 'ways', 'order', 'term', 'terms', 'feature', 'features', 'aspect', 'aspects',
    'multiple', 'single', 'wide', 'large', 'small', 'high', 'low', 'good', 'better', 'best',
    'effectively', 'efficiently', 'successfully', 'typically', 'recently', 'often',
    'usually', 'currently', 'recently', 'much', 'within', 'across', 'among', 'upon',
    'towards', 'toward', 'regarding', 'although', 'despite', 'whether', 'furthermore',
}

import re

def is_clean_label(term):
    """Check if a term is a clean, meaningful label (not noisy)."""
    # Skip if too short
    if len(term) < 3:
        return False
    
    # Skip if contains punctuation at end (e.g., "users.", "this,", "findings,")
    if term[-1] in '.,;:!?)]\'\"':
        return False
    
    # Skip if starts with punctuation or numbers
    if term[0] in '.,;:!?(["\'' or term[0].isdigit():
        return False
    
    # Explicitly check for common encoding issues / garbled characters
    # These are smart quotes, special characters that appear corrupted
    GARBLED_PATTERNS = [
        "'", "'", "–", "—", "…", "ˆ", "˜",  # Smart quotes and dashes
        "Ã", "Â", "â€", "ï¿½", "�",  # Common mojibake patterns
        "\u2019", "\u2018", "\u201c", "\u201d",  # Unicode quotes
        "\ufffd",  # Replacement character
    ]
    for pattern in GARBLED_PATTERNS:
        if pattern in term:
            return False
    
    # Skip terms ending with 'f, 's, 't etc (corrupted apostrophe patterns)
    if re.search(r"[''`'][a-z]$", term):
        return False
    
    # Skip if contains encoding issues (non-ASCII that looks corrupted)
    # Check for any non-ASCII characters
    try:
        term.encode('ascii')
    except UnicodeEncodeError:
        return False  # Reject all non-ASCII for cleaner results
    
    # Skip if mostly non-alphabetic
    alpha_count = sum(1 for c in term if c.isalpha())
    if alpha_count < len(term) * 0.8:  # Increased from 0.7
        return False
    
    # Skip if looks like a number pattern (e.g., "(1)", "(2)", "1.", "2)")
    if re.match(r'^\(?\d+[\.\)]*$', term):
        return False
    
    # Skip single letters or very short meaningless terms
    if re.match(r'^[a-z]$', term.lower()):
        return False
    
    # Skip terms with embedded numbers (e.g., "study1", "type2")
    if re.search(r'\d', term):
        return False
    
    return True


def load_papers_for_years(start_year, end_year):
    """Load papers from year range and extract terms.
    
    Returns:
        paper_texts: dict mapping paper_id -> lowercased text
        paper_metadata: dict mapping paper_id -> {doi, title, year}
    """
    paper_texts = {}
    paper_metadata = {}
    
    data_dir = Path('data/raw/by_year')
    for year in range(start_year, end_year + 1):
        data_path = data_dir / f'{year}.jsonl'
        if not data_path.exists():
            continue
            
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                paper = json.loads(line)
                doi = paper.get('doi', '')
                title = paper.get('title', '')
                paper_id = f"{year}_{paper.get('key', doi or 'unknown')}"
                
                # Store metadata
                paper_metadata[paper_id] = {
                    'doi': doi,
                    'title': title,
                    'year': year
                }
                
                # Collect all terms from title + abstract + keywords
                text = ''
                text += title + ' '
                text += paper.get('abstract', '') + ' '
                keywords = paper.get('author_keywords', [])
                if isinstance(keywords, list):
                    text += ' '.join(keywords) + ' '
                
                text = text.lower()
                paper_texts[paper_id] = text
                
    return paper_texts, paper_metadata


def build_cooccurrence(paper_texts, model, top_n=800):
    """Build co-occurrence matrix from paper texts.
    
    Returns:
        cooc: dict of dict of int (co-occurrence counts)
        term_to_papers: dict mapping term -> set of paper_ids
        paper_to_terms: dict mapping paper_id -> set of terms
        cooc_papers: dict mapping (t1, t2) -> list of paper_ids where both co-occur
    """
    paper_to_terms = defaultdict(set)
    term_to_papers = defaultdict(set)
    cooc = defaultdict(lambda: defaultdict(int))
    cooc_papers = defaultdict(list)  # (t1, t2) -> [paper_ids]
    
    vocab = [w for w in model.wv.index_to_key[:top_n] 
             if w.lower() not in STOPWORDS and len(w) > 2 and is_clean_label(w)]
    
    for paper_id, text in paper_texts.items():
        for w in vocab:
            if w in text or w.replace('_', ' ') in text:
                paper_to_terms[paper_id].add(w)
                term_to_papers[w].add(paper_id)
    
    # Build co-occurrence and track papers
    for paper_id, terms in paper_to_terms.items():
        terms_list = list(terms)
        for i, t1 in enumerate(terms_list):
            for t2 in terms_list[i+1:]:
                cooc[t1][t2] += 1
                cooc[t2][t1] += 1
                # Store paper for both orderings
                key = tuple(sorted([t1, t2]))
                cooc_papers[key].append(paper_id)
    
    return cooc, term_to_papers, paper_to_terms, cooc_papers


def cosine_sim(model, w1, w2):
    """Calculate cosine similarity between two words."""
    try:
        v1, v2 = model.wv[w1], model.wv[w2]
        return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    except KeyError:
        return 0.0


def main():
    print("=" * 100)
    print("TEMPORAL FUSION PAIR ANALYSIS")
    print(f"Past Window: {PAST_WINDOW[0]}-{PAST_WINDOW[1]}")
    print(f"Future Window: {FUTURE_WINDOW[0]}-{FUTURE_WINDOW[1]}")
    print(f"Semantic Model: {SEMANTIC_MODEL_YEAR}")
    print("=" * 100)
    
    # Load semantic model from end of past window
    model_path = Path(f'models/slices/{SEMANTIC_MODEL_YEAR}.model')
    print(f"\nLoading Word2Vec model from {model_path}...")
    model = Word2Vec.load(str(model_path))
    
    # Load papers for past and future windows (now includes metadata)
    print(f"\nLoading papers from past window ({PAST_WINDOW[0]}-{PAST_WINDOW[1]})...")
    past_papers, past_metadata = load_papers_for_years(PAST_WINDOW[0], PAST_WINDOW[1])
    print(f"  Loaded {len(past_papers)} papers")
    
    print(f"\nLoading papers from future window ({FUTURE_WINDOW[0]}-{FUTURE_WINDOW[1]})...")
    future_papers, future_metadata = load_papers_for_years(FUTURE_WINDOW[0], FUTURE_WINDOW[1])
    print(f"  Loaded {len(future_papers)} papers")
    
    # Build co-occurrence matrices (now includes cooc_papers)
    print("\nBuilding co-occurrence for past window...")
    past_cooc, past_term_papers, _, past_cooc_papers = build_cooccurrence(past_papers, model)
    print(f"  Terms in past: {len(past_term_papers)}")
    
    print("Building co-occurrence for future window...")
    future_cooc, future_term_papers, _, future_cooc_papers = build_cooccurrence(future_papers, model)
    print(f"  Terms in future: {len(future_term_papers)}")
    
    # Get vocabulary that exists in both windows (with quality filtering)
    vocab = [w for w in model.wv.index_to_key[:800]
             if w.lower() not in STOPWORDS 
             and len(w) > 2
             and is_clean_label(w)
             and len(past_term_papers.get(w, set())) >= MIN_PAPERS_PER_TERM
             and len(future_term_papers.get(w, set())) >= MIN_PAPERS_PER_TERM]
    
    print(f"\nAnalyzing {len(vocab)} terms with >= {MIN_PAPERS_PER_TERM} papers in both windows")
    
    # Find fusion pairs
    candidates = []
    for i, w1 in enumerate(vocab):
        for w2 in vocab[i+1:]:
            sim = cosine_sim(model, w1, w2)
            past_count = past_cooc[w1].get(w2, 0)
            future_count = future_cooc[w1].get(w2, 0)
            
            # Check fusion criteria
            if (sim >= MIN_SEMANTIC_SIM and 
                past_count <= MAX_PAST_COOC and 
                future_count >= MIN_FUTURE_COOC):
                
                delta = future_count - past_count
                candidates.append({
                    'w1': w1,
                    'w2': w2,
                    'similarity': sim,
                    'past_cooc': past_count,
                    'future_cooc': future_count,
                    'delta_cooc': delta,
                    'past_papers_w1': len(past_term_papers.get(w1, set())),
                    'past_papers_w2': len(past_term_papers.get(w2, set())),
                    'future_papers_w1': len(future_term_papers.get(w1, set())),
                    'future_papers_w2': len(future_term_papers.get(w2, set())),
                })
    
    # Sort by delta (fusion strength), then by similarity
    candidates.sort(key=lambda x: (x['delta_cooc'], x['similarity']), reverse=True)
    
    print("\n" + "=" * 120)
    print(f"SEMANTIC-COOCCURRENCE GAP PAIRS (Hidden Fusions) - Found {len(candidates)} pairs")
    print("Criteria: semantic_sim >= {:.2f}, past_cooc <= {}, future_cooc >= {}".format(
        MIN_SEMANTIC_SIM, MAX_PAST_COOC, MIN_FUTURE_COOC))
    print("=" * 120)
    print(f"{'Rank':<5} {'Pair':<50} {'Sim':<8} {'Past':<6} {'Future':<8} {'Delta':<7} {'Type'}")
    print("-" * 120)
    
    # Categorize pairs
    for i, c in enumerate(candidates[:100], 1):
        pair = f"{c['w1']} x {c['w2']}"
        
        # Determine fusion type
        if c['past_cooc'] == 0:
            fusion_type = "ZERO->FUSION"
        elif c['delta_cooc'] >= 10:
            fusion_type = "BREAKTHROUGH"
        elif c['delta_cooc'] >= 5:
            fusion_type = "STRONG"
        else:
            fusion_type = "EMERGING"
            
        print(f"{i:<5} {pair:<50} {c['similarity']:<8.3f} {c['past_cooc']:<6} {c['future_cooc']:<8} {c['delta_cooc']:<7} {fusion_type}")
    
    # Summary statistics
    print("\n" + "=" * 120)
    print("SUMMARY STATISTICS")
    print("=" * 120)
    
    zero_to_fusion = [c for c in candidates if c['past_cooc'] == 0]
    breakthrough = [c for c in candidates if c['delta_cooc'] >= 10]
    strong = [c for c in candidates if 5 <= c['delta_cooc'] < 10]
    
    print(f"Total fusion pairs found: {len(candidates)}")
    print(f"  ZERO->FUSION (past=0, future>=3): {len(zero_to_fusion)}")
    print(f"  BREAKTHROUGH (delta>=10): {len(breakthrough)}")
    print(f"  STRONG (5<=delta<10): {len(strong)}")
    
    # Export to CSV
    output_path = Path('results/temporal_fusion_pairs.csv')
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'rank', 'term1', 'term2', 'semantic_similarity',
            'past_cooccurrence', 'future_cooccurrence', 'delta',
            'fusion_type', 'past_papers_term1', 'past_papers_term2',
            'future_papers_term1', 'future_papers_term2'
        ])
        writer.writeheader()
        
        for i, c in enumerate(candidates, 1):
            if c['past_cooc'] == 0:
                fusion_type = "ZERO_TO_FUSION"
            elif c['delta_cooc'] >= 10:
                fusion_type = "BREAKTHROUGH"
            elif c['delta_cooc'] >= 5:
                fusion_type = "STRONG"
            else:
                fusion_type = "EMERGING"
                
            writer.writerow({
                'rank': i,
                'term1': c['w1'],
                'term2': c['w2'],
                'semantic_similarity': round(c['similarity'], 4),
                'past_cooccurrence': c['past_cooc'],
                'future_cooccurrence': c['future_cooc'],
                'delta': c['delta_cooc'],
                'fusion_type': fusion_type,
                'past_papers_term1': c['past_papers_w1'],
                'past_papers_term2': c['past_papers_w2'],
                'future_papers_term1': c['future_papers_w1'],
                'future_papers_term2': c['future_papers_w2'],
            })
    
    print(f"\nResults exported to: {output_path}")
    
    # High-quality examples for presentation (Top 20) with DOI evidence
    print("\n" + "=" * 120)
    print("TOP 20 HIGH-QUALITY EXAMPLES FOR PRESENTATION (WITH DOI EVIDENCE)")
    print("=" * 120)
    
    for i, c in enumerate(candidates[:20], 1):
        pair = f"{c['w1']} x {c['w2']}"
        print(f"\n{i}. {pair}")
        print(f"   Semantic Similarity: {c['similarity']:.3f}")
        print(f"   Past ({PAST_WINDOW[0]}-{PAST_WINDOW[1]}): {c['past_cooc']} co-occurrences")
        print(f"   Future ({FUTURE_WINDOW[0]}-{FUTURE_WINDOW[1]}): {c['future_cooc']} co-occurrences")
        print(f"   Delta: +{c['delta_cooc']} (fusion strength)")
        
        # Get paper DOIs for this pair in the future window
        key = tuple(sorted([c['w1'], c['w2']]))
        future_paper_ids = future_cooc_papers.get(key, [])
        
        if future_paper_ids:
            print(f"   Evidence Papers ({len(future_paper_ids)} total):")
            for paper_id in future_paper_ids[:5]:  # Show up to 5 DOIs
                meta = future_metadata.get(paper_id, {})
                doi = meta.get('doi', '')
                title = meta.get('title', 'Unknown')[:60]
                year = meta.get('year', '?')
                if doi:
                    print(f"      - [{year}] https://doi.org/{doi}")
                    print(f"        \"{title}...\"")
                else:
                    print(f"      - [{year}] (no DOI) \"{title}...\"")
            if len(future_paper_ids) > 5:
                print(f"      ... and {len(future_paper_ids) - 5} more papers")


if __name__ == '__main__':
    main()
