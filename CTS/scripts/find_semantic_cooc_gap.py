"""
Find pairs that are semantically similar but NOT co-occurring in papers.
These are the "hidden bridges" that H1 topology can detect but co-occurrence cannot.

Focuses on meaningful HCI concepts, filtering stopwords.
"""

import json
from pathlib import Path
from gensim.models import Word2Vec
import numpy as np
from collections import defaultdict

# Stopwords to exclude
STOPWORDS = {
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
    'use', 'used', 'using', 'users', 'user', 'study', 'paper', 'research',
    'findings', 'results', 'work', 'approach', 'method', 'methods', 'based',
    'two', 'one', 'three', 'many', 'however', 'thus', 'therefore', 'presents',
    'show', 'shows', 'shown', 'found', 'provide', 'provides', 'including',
    'different', 'understand', 'understanding', 'exploring', 'explore',
    'details:', '(e.g.,', 'e.g.,', 'i.e.,', 'etc.', 'e.g.', 'i.e.', 'via',
    'designing', 'designed', 'design', 'developed', 'propose', 'proposed',
    'our', 'their', 'current', 'previous', 'existing', 'potential', 'conducted',
}

# Load 2024 model
model_path = Path('models/slices/2024.model')
model = Word2Vec.load(str(model_path))

# Load papers to get co-occurrence data
data_path = Path('data/raw/by_year/2024.jsonl')
paper_to_terms = defaultdict(set)
term_to_papers = defaultdict(set)

with open(data_path, 'r', encoding='utf-8') as f:
    for line in f:
        if not line.strip():
            continue
        paper = json.loads(line)
        paper_id = paper.get('key', paper.get('doi', 'unknown'))
        
        # Collect all terms from title + abstract + keywords
        text = ''
        text += paper.get('title', '') + ' '
        text += paper.get('abstract', '') + ' '
        keywords = paper.get('author_keywords', [])
        if isinstance(keywords, list):
            text += ' '.join(keywords) + ' '
        
        text = text.lower()
        for w in model.wv.index_to_key[:800]:  # Expand to 800 words
            if w.lower() in STOPWORDS or len(w) < 3:
                continue
            if w in text or w.replace('_', ' ') in text:
                paper_to_terms[paper_id].add(w)
                term_to_papers[w].add(paper_id)

print(f"Papers with concepts: {len(paper_to_terms)}")
print(f"Unique concepts: {len(term_to_papers)}")

# Build co-occurrence counts
cooc = defaultdict(lambda: defaultdict(int))
for paper_id, terms in paper_to_terms.items():
    terms_list = list(terms)
    for i, t1 in enumerate(terms_list):
        for t2 in terms_list[i+1:]:
            cooc[t1][t2] += 1
            cooc[t2][t1] += 1

# Find pairs with HIGH semantic similarity but LOW co-occurrence
def cosine_sim(w1, w2):
    v1, v2 = model.wv[w1], model.wv[w2]
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))

# Filter for meaningful words
meaningful_words = [w for w in model.wv.index_to_key[:800] 
                   if w.lower() not in STOPWORDS 
                   and len(w) > 2 
                   and w in term_to_papers 
                   and len(term_to_papers[w]) >= 5]
print(f'Analyzing {len(meaningful_words)} meaningful words with >= 5 papers')

candidates = []
for i, w1 in enumerate(meaningful_words):
    for w2 in meaningful_words[i+1:]:
        sim = cosine_sim(w1, w2)
        cooc_count = cooc[w1][w2]
        
        # Semantic similarity > 0.35 but co-occurrence <= 3
        if sim > 0.35 and cooc_count <= 3:
            candidates.append({
                'w1': w1,
                'w2': w2,
                'similarity': sim,
                'cooccurrence': cooc_count,
                'papers_w1': len(term_to_papers[w1]),
                'papers_w2': len(term_to_papers[w2]),
            })

# Sort by similarity descending
candidates.sort(key=lambda x: x['similarity'], reverse=True)

print()
print('='*90)
print('SEMANTICALLY SIMILAR BUT NOT CO-OCCURRING PAIRS (Top 30)')
print('These pairs form H1 "bridges" - concepts linked by semantics but NOT by explicit labels')
print('='*90)
print(f'{"Pair":45} {"Similarity":>12} {"CoOccur":>8} {"Papers1":>8} {"Papers2":>8}')
print('-'*90)
for c in candidates[:30]:
    pair = f"{c['w1']} - {c['w2']}"
    print(f"{pair:45} {c['similarity']:>12.3f} {c['cooccurrence']:>8} {c['papers_w1']:>8} {c['papers_w2']:>8}")

# HIGH co-occurrence pairs for contrast
print()
print('='*90)
print('HIGH CO-OCCURRENCE PAIRS (for contrast - these are "obvious" relationships)')
print('='*90)
print(f'{"Pair":45} {"Similarity":>12} {"CoOccur":>8} {"Papers1":>8} {"Papers2":>8}')
print('-'*90)
high_cooc = []
for i, w1 in enumerate(meaningful_words):
    for w2 in meaningful_words[i+1:]:
        sim = cosine_sim(w1, w2)
        cooc_count = cooc[w1][w2]
        if cooc_count >= 20:
            high_cooc.append({
                'w1': w1,
                'w2': w2,
                'similarity': sim,
                'cooccurrence': cooc_count,
                'papers_w1': len(term_to_papers[w1]),
                'papers_w2': len(term_to_papers[w2]),
            })
high_cooc.sort(key=lambda x: x['cooccurrence'], reverse=True)
for c in high_cooc[:15]:
    pair = f"{c['w1']} - {c['w2']}"
    print(f"{pair:45} {c['similarity']:>12.3f} {c['cooccurrence']:>8} {c['papers_w1']:>8} {c['papers_w2']:>8}")
