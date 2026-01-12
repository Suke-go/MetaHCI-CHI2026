"""
Fair Baseline Comparison: Common Edge Set
==========================================
Evaluates Co-occurrence and LDA on the SAME set of edges.
"""

import json
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import numpy as np
import re

try:
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

CORPUS_DIR = Path("data/corpus")
OUTPUT_DIR = Path("results/edge_validation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [2015, 2020, 2024]


def load_corpus(year):
    filepath = CORPUS_DIR / f"{year}.txt"
    if not filepath.exists():
        return None
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()


def tokenize(text):
    return re.findall(r'\b[a-z]{3,15}\b', text.lower())


def get_sentences(text):
    lines = text.strip().split('\n')
    return [line.strip() for line in lines if len(line.strip()) > 20]


def compute_cooccurrence(text, min_freq=5):
    """Compute normalized co-occurrence scores."""
    sentences = get_sentences(text)
    
    word_freq = defaultdict(int)
    for sent in sentences:
        for w in set(tokenize(sent)):
            word_freq[w] += 1
    
    vocab = {w for w, f in word_freq.items() if f >= min_freq}
    
    cooc = defaultdict(int)
    for sent in sentences:
        words = set(tokenize(sent)) & vocab
        for w1, w2 in combinations(sorted(words), 2):
            cooc[(w1, w2)] += 1
    
    if cooc:
        max_val = max(cooc.values())
        return {f"{k[0]}-{k[1]}": v / max_val for k, v in cooc.items()}
    return {}


def compute_lda_scores(text, n_topics=15, min_df=5):
    """Compute LDA-based edge scores."""
    if not HAS_SKLEARN:
        return {}
    
    sentences = get_sentences(text)
    
    vectorizer = CountVectorizer(max_df=0.7, min_df=min_df, stop_words='english')
    try:
        doc_term = vectorizer.fit_transform(sentences)
    except ValueError:
        return {}
    
    vocab = vectorizer.get_feature_names_out()
    
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=10)
    lda.fit(doc_term)
    
    word_topic = lda.components_.T
    word_topic_norm = word_topic / (word_topic.sum(axis=1, keepdims=True) + 1e-10)
    
    # Use ALL words in vocab, not just top per topic
    scores = {}
    n_words = len(vocab)
    
    # Compute similarities for top 500 words by frequency
    word_importance = doc_term.sum(axis=0).A1
    top_word_idx = word_importance.argsort()[-500:]
    
    for i, idx1 in enumerate(top_word_idx):
        for idx2 in top_word_idx[i+1:]:
            v1 = word_topic_norm[idx1]
            v2 = word_topic_norm[idx2]
            sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10))
            if sim > 0.01:
                w1, w2 = sorted([vocab[idx1], vocab[idx2]])
                scores[f"{w1}-{w2}"] = sim
    
    return scores


def classify_trend(s_past, s_present, threshold=0.15):
    if s_past == 0:
        return 'NEW' if s_present > 0 else 'ABSENT'
    ratio = (s_present - s_past) / s_past
    if ratio > threshold:
        return 'RISING'
    elif ratio < -threshold:
        return 'FALLING'
    return 'STABLE'


def actual_trend(s_present, s_future, threshold=0.15):
    if s_present == 0:
        return 'NEW' if s_future > 0 else 'ABSENT'
    ratio = (s_future - s_present) / s_present
    if ratio > threshold:
        return 'ROSE'
    elif ratio < -threshold:
        return 'FELL'
    return 'STAYED'


def evaluate_on_common_edges(cooc_edges, lda_edges):
    """Evaluate both methods on common edge set."""
    # Find edges present in both methods AND in all 3 years
    common_2015 = set(cooc_edges[2015].keys()) & set(lda_edges[2015].keys())
    common_2020 = set(cooc_edges[2020].keys()) & set(lda_edges[2020].keys())
    common_2024 = set(cooc_edges[2024].keys()) & set(lda_edges[2024].keys())
    
    common_all = common_2015 & common_2020 & common_2024
    
    print(f"\nCommon edges across all years: {len(common_all)}")
    
    results = {
        'cooc': {'correct': 0, 'total': 0, 'details': []},
        'lda': {'correct': 0, 'total': 0, 'details': []}
    }
    
    for edge in common_all:
        # Co-occurrence
        s15_c = cooc_edges[2015][edge]
        s20_c = cooc_edges[2020][edge]
        s24_c = cooc_edges[2024][edge]
        
        pred_c = classify_trend(s15_c, s20_c)
        actual_c = actual_trend(s20_c, s24_c)
        correct_c = (
            (pred_c == 'RISING' and actual_c == 'ROSE') or
            (pred_c == 'FALLING' and actual_c == 'FELL') or
            (pred_c == 'STABLE' and actual_c == 'STAYED') or
            (pred_c == 'NEW' and actual_c in ['ROSE', 'STAYED', 'NEW'])
        )
        
        results['cooc']['total'] += 1
        if correct_c:
            results['cooc']['correct'] += 1
        results['cooc']['details'].append({'edge': edge, 'pred': pred_c, 'actual': actual_c, 'correct': correct_c})
        
        # LDA
        s15_l = lda_edges[2015][edge]
        s20_l = lda_edges[2020][edge]
        s24_l = lda_edges[2024][edge]
        
        pred_l = classify_trend(s15_l, s20_l)
        actual_l = actual_trend(s20_l, s24_l)
        correct_l = (
            (pred_l == 'RISING' and actual_l == 'ROSE') or
            (pred_l == 'FALLING' and actual_l == 'FELL') or
            (pred_l == 'STABLE' and actual_l == 'STAYED') or
            (pred_l == 'NEW' and actual_l in ['ROSE', 'STAYED', 'NEW'])
        )
        
        results['lda']['total'] += 1
        if correct_l:
            results['lda']['correct'] += 1
        results['lda']['details'].append({'edge': edge, 'pred': pred_l, 'actual': actual_l, 'correct': correct_l})
    
    return results


def main():
    print("="*70)
    print("FAIR BASELINE COMPARISON (Common Edge Set)")
    print("="*70)
    
    # Load corpus
    print("\nLoading corpus...")
    corpus = {}
    for year in YEARS:
        text = load_corpus(year)
        if text:
            corpus[year] = text
            print(f"  {year}: {len(get_sentences(text)):,} sentences")
    
    # Compute scores for each method
    print("\n" + "-"*70)
    print("Computing Co-occurrence scores...")
    print("-"*70)
    cooc_edges = {}
    for year in YEARS:
        cooc_edges[year] = compute_cooccurrence(corpus[year], min_freq=5)
        print(f"  {year}: {len(cooc_edges[year]):,} edges")
    
    print("\n" + "-"*70)
    print("Computing LDA scores...")
    print("-"*70)
    lda_edges = {}
    for year in YEARS:
        lda_edges[year] = compute_lda_scores(corpus[year], n_topics=15, min_df=5)
        print(f"  {year}: {len(lda_edges[year]):,} edges")
    
    # Evaluate on common edges
    print("\n" + "-"*70)
    print("Evaluating on COMMON edges only...")
    print("-"*70)
    
    results = evaluate_on_common_edges(cooc_edges, lda_edges)
    
    # Summary
    print("\n" + "="*70)
    print("RESULTS (Same Edge Set)")
    print("="*70)
    
    print(f"\n{'Method':<20} {'Correct':>10} {'Total':>10} {'Accuracy':>12}")
    print("-"*55)
    
    for method in ['cooc', 'lda']:
        r = results[method]
        acc = r['correct'] / r['total'] * 100 if r['total'] > 0 else 0
        name = 'Co-occurrence' if method == 'cooc' else 'LDA'
        print(f"{name:<20} {r['correct']:>10} {r['total']:>10} {acc:>11.1f}%")
    
    # Detailed breakdown by prediction class
    print("\n" + "-"*70)
    print("Breakdown by Prediction Class:")
    print("-"*70)
    
    for method in ['cooc', 'lda']:
        name = 'Co-occurrence' if method == 'cooc' else 'LDA'
        print(f"\n{name}:")
        
        class_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
        for d in results[method]['details']:
            class_stats[d['pred']]['total'] += 1
            if d['correct']:
                class_stats[d['pred']]['correct'] += 1
        
        for cls in ['RISING', 'FALLING', 'STABLE', 'NEW']:
            if class_stats[cls]['total'] > 0:
                acc = class_stats[cls]['correct'] / class_stats[cls]['total'] * 100
                print(f"  {cls:>10}: {class_stats[cls]['correct']}/{class_stats[cls]['total']} ({acc:.1f}%)")
    
    # Save results
    output = {
        'cooccurrence': {
            'accuracy': results['cooc']['correct'] / results['cooc']['total'] * 100 if results['cooc']['total'] > 0 else 0,
            'correct': results['cooc']['correct'],
            'total': results['cooc']['total']
        },
        'lda': {
            'accuracy': results['lda']['correct'] / results['lda']['total'] * 100 if results['lda']['total'] > 0 else 0,
            'correct': results['lda']['correct'],
            'total': results['lda']['total']
        },
        'n_common_edges': results['cooc']['total']
    }
    
    output_path = OUTPUT_DIR / "fair_comparison.json"
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
