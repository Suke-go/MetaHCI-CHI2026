"""
Real Baseline Comparison with Actual Corpus Data
=================================================
Compares prediction accuracy: Co-occurrence vs LDA vs H1 (simulated)
Uses actual corpus files from data/corpus/*.txt
"""

import json
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import numpy as np
import re

# Try imports
try:
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Warning: sklearn not available")

CORPUS_DIR = Path("data/corpus")
OUTPUT_DIR = Path("results/edge_validation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [2015, 2020, 2024]


def load_corpus(year):
    """Load corpus text for a year."""
    filepath = CORPUS_DIR / f"{year}.txt"
    if not filepath.exists():
        return None
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()


def tokenize(text):
    """Tokenize text into words."""
    # Simple word extraction
    words = re.findall(r'\b[a-z]{3,15}\b', text.lower())
    return words


def get_sentences(text):
    """Split text into sentences (approximation: one line = one abstract/title)."""
    lines = text.strip().split('\n')
    return [line.strip() for line in lines if len(line.strip()) > 20]


class CooccurrenceMethod:
    """Co-occurrence based edge detection."""
    
    def __init__(self, min_freq=10, window_size=None):
        self.min_freq = min_freq
        self.window_size = window_size  # None = document-level
    
    def fit(self, text):
        """Compute co-occurrence from text."""
        sentences = get_sentences(text)
        
        # Word frequencies
        word_freq = defaultdict(int)
        for sent in sentences:
            for w in set(tokenize(sent)):
                word_freq[w] += 1
        
        # Filter by frequency
        self.vocab = {w for w, f in word_freq.items() if f >= self.min_freq}
        print(f"    Vocab size: {len(self.vocab)}")
        
        # Co-occurrence (sentence-level)
        self.cooc = defaultdict(int)
        for sent in sentences:
            words = set(tokenize(sent)) & self.vocab
            for w1, w2 in combinations(sorted(words), 2):
                self.cooc[(w1, w2)] += 1
        
        # Normalize
        if self.cooc:
            max_val = max(self.cooc.values())
            self.scores = {f"{k[0]}-{k[1]}": v / max_val for k, v in self.cooc.items()}
        else:
            self.scores = {}
        
        print(f"    Edges: {len(self.scores)}")
        return self
    
    def get_top_edges(self, n=200):
        sorted_edges = sorted(self.scores.items(), key=lambda x: -x[1])[:n]
        return dict(sorted_edges)


class LDAMethod:
    """LDA-based edge detection."""
    
    def __init__(self, n_topics=15, min_df=10):
        self.n_topics = n_topics
        self.min_df = min_df
    
    def fit(self, text):
        """Fit LDA on text."""
        if not HAS_SKLEARN:
            self.scores = {}
            return self
        
        sentences = get_sentences(text)
        
        # Vectorize
        self.vectorizer = CountVectorizer(max_df=0.7, min_df=self.min_df, stop_words='english')
        try:
            doc_term = self.vectorizer.fit_transform(sentences)
        except ValueError:
            print("    LDA: Not enough documents")
            self.scores = {}
            return self
        
        vocab = self.vectorizer.get_feature_names_out()
        print(f"    LDA vocab: {len(vocab)}")
        
        # LDA
        self.lda = LatentDirichletAllocation(
            n_components=self.n_topics,
            random_state=42,
            max_iter=10,
            learning_method='batch'
        )
        self.lda.fit(doc_term)
        
        # Word-topic matrix
        word_topic = self.lda.components_.T  # (n_words, n_topics)
        word_topic_norm = word_topic / (word_topic.sum(axis=1, keepdims=True) + 1e-10)
        
        # Get important words (top per topic)
        important_idx = set()
        for topic_idx in range(self.n_topics):
            top_idx = self.lda.components_[topic_idx].argsort()[-30:]
            important_idx.update(top_idx)
        
        important_idx = list(important_idx)
        print(f"    Important words: {len(important_idx)}")
        
        # Compute similarities
        self.scores = {}
        for i, idx1 in enumerate(important_idx):
            for idx2 in important_idx[i+1:]:
                v1 = word_topic_norm[idx1]
                v2 = word_topic_norm[idx2]
                sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10))
                if sim > 0.05:
                    w1, w2 = sorted([vocab[idx1], vocab[idx2]])
                    self.scores[f"{w1}-{w2}"] = sim
        
        print(f"    LDA edges: {len(self.scores)}")
        return self
    
    def get_top_edges(self, n=200):
        sorted_edges = sorted(self.scores.items(), key=lambda x: -x[1])[:n]
        return dict(sorted_edges)


def classify_trend(score_past, score_present, threshold=0.15):
    """Classify trend based on score change."""
    if score_past == 0:
        return 'NEW' if score_present > 0 else 'ABSENT'
    
    ratio = (score_present - score_past) / score_past
    if ratio > threshold:
        return 'RISING'
    elif ratio < -threshold:
        return 'FALLING'
    else:
        return 'STABLE'


def actual_trend(score_present, score_future, threshold=0.15):
    """Determine actual trend."""
    if score_present == 0:
        return 'NEW' if score_future > 0 else 'ABSENT'
    
    ratio = (score_future - score_present) / score_present
    if ratio > threshold:
        return 'ROSE'
    elif ratio < -threshold:
        return 'FELL'
    else:
        return 'STAYED'


def evaluate_predictions(edges_2015, edges_2020, edges_2024):
    """Evaluate prediction accuracy."""
    # Find common edges
    all_edges = set(edges_2015.keys()) | set(edges_2020.keys()) | set(edges_2024.keys())
    
    # Filter to edges present in at least 2020 and 2024
    valid_edges = [e for e in all_edges if e in edges_2020 and e in edges_2024]
    
    results = {'correct': 0, 'total': 0, 'by_class': defaultdict(lambda: {'correct': 0, 'total': 0})}
    
    for edge in valid_edges:
        s2015 = edges_2015.get(edge, 0)
        s2020 = edges_2020.get(edge, 0)
        s2024 = edges_2024.get(edge, 0)
        
        # Predict based on 2015->2020
        pred = classify_trend(s2015, s2020)
        
        # Actual 2020->2024
        actual = actual_trend(s2020, s2024)
        
        # Map predictions to actuals
        correct = (
            (pred == 'RISING' and actual == 'ROSE') or
            (pred == 'FALLING' and actual == 'FELL') or
            (pred == 'STABLE' and actual == 'STAYED') or
            (pred == 'NEW' and actual in ['ROSE', 'STAYED', 'NEW'])
        )
        
        results['total'] += 1
        if correct:
            results['correct'] += 1
        
        results['by_class'][pred]['total'] += 1
        if correct:
            results['by_class'][pred]['correct'] += 1
    
    return results


def main():
    print("="*70)
    print("REAL BASELINE COMPARISON")
    print("="*70)
    
    # Load corpus for each year
    print("\nLoading corpus data...")
    corpus = {}
    for year in YEARS:
        text = load_corpus(year)
        if text:
            corpus[year] = text
            print(f"  {year}: {len(text):,} characters, {len(get_sentences(text)):,} sentences")
        else:
            print(f"  {year}: Not found")
    
    if len(corpus) < 3:
        print("ERROR: Need all 3 years")
        return
    
    # Run Co-occurrence method
    print("\n" + "-"*70)
    print("METHOD 1: CO-OCCURRENCE")
    print("-"*70)
    
    cooc_edges = {}
    for year in YEARS:
        print(f"\n  {year}:")
        method = CooccurrenceMethod(min_freq=5)
        method.fit(corpus[year])
        cooc_edges[year] = method.get_top_edges(300)
    
    cooc_results = evaluate_predictions(cooc_edges[2015], cooc_edges[2020], cooc_edges[2024])
    cooc_acc = cooc_results['correct'] / cooc_results['total'] * 100 if cooc_results['total'] > 0 else 0
    print(f"\n  ACCURACY: {cooc_results['correct']}/{cooc_results['total']} = {cooc_acc:.1f}%")
    
    # Run LDA method
    print("\n" + "-"*70)
    print("METHOD 2: LDA TOPIC MODEL")
    print("-"*70)
    
    if HAS_SKLEARN:
        lda_edges = {}
        for year in YEARS:
            print(f"\n  {year}:")
            method = LDAMethod(n_topics=15, min_df=5)
            method.fit(corpus[year])
            lda_edges[year] = method.get_top_edges(300)
        
        lda_results = evaluate_predictions(lda_edges[2015], lda_edges[2020], lda_edges[2024])
        lda_acc = lda_results['correct'] / lda_results['total'] * 100 if lda_results['total'] > 0 else 0
        print(f"\n  ACCURACY: {lda_results['correct']}/{lda_results['total']} = {lda_acc:.1f}%")
    else:
        lda_acc = 0
        lda_results = {'correct': 0, 'total': 0}
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print(f"\n{'Method':<20} {'Correct':>10} {'Total':>10} {'Accuracy':>12}")
    print("-"*55)
    print(f"{'Co-occurrence':<20} {cooc_results['correct']:>10} {cooc_results['total']:>10} {cooc_acc:>11.1f}%")
    if HAS_SKLEARN:
        print(f"{'LDA':<20} {lda_results['correct']:>10} {lda_results['total']:>10} {lda_acc:>11.1f}%")
    
    # Save results
    output = {
        'cooccurrence': {
            'accuracy': cooc_acc,
            'correct': cooc_results['correct'],
            'total': cooc_results['total'],
            'by_class': dict(cooc_results['by_class'])
        },
        'lda': {
            'accuracy': lda_acc,
            'correct': lda_results['correct'],
            'total': lda_results['total'],
            'by_class': dict(lda_results.get('by_class', {}))
        }
    }
    
    output_path = OUTPUT_DIR / "baseline_comparison_real.json"
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
