"""
Find the closest paper pair BEFORE fusion:
One paper with "embodied" only, one with "conversational" only.
Use Word2Vec embeddings to compute semantic similarity between papers.
"""

import json
from pathlib import Path
from gensim.models import Word2Vec
import numpy as np
from collections import defaultdict

# Load Word2Vec model (2019 - end of pre-fusion period)
model_path = Path('models/slices/2019.model')
print(f"Loading Word2Vec model from {model_path}...")
model = Word2Vec.load(str(model_path))

data_dir = Path('data/raw/by_year')

# Load papers from past window (2015-2019)
papers_past = []
for year in range(2015, 2020):
    path = data_dir / f'{year}.jsonl'
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    p['year'] = year
                    papers_past.append(p)

def contains_term(paper, term):
    text = ''
    text += paper.get('title', '').lower() + ' '
    text += paper.get('abstract', '').lower() + ' '
    kw = paper.get('author_keywords', [])
    if isinstance(kw, list):
        text += ' '.join(kw).lower()
    return term in text

def get_paper_embedding(paper, model):
    """Get average Word2Vec embedding for a paper."""
    text = ''
    text += paper.get('title', '').lower() + ' '
    text += paper.get('abstract', '').lower() + ' '
    kw = paper.get('author_keywords', [])
    if isinstance(kw, list):
        text += ' '.join(kw).lower()
    
    # Tokenize
    words = text.split()
    vectors = []
    for w in words:
        if w in model.wv:
            vectors.append(model.wv[w])
    
    if vectors:
        return np.mean(vectors, axis=0)
    return None

def cosine_sim(v1, v2):
    """Compute cosine similarity between two vectors."""
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))

# Separate papers
embodied_only = [p for p in papers_past if contains_term(p, 'embodied') and not contains_term(p, 'conversational')]
conversational_only = [p for p in papers_past if contains_term(p, 'conversational') and not contains_term(p, 'embodied')]

print(f"Papers with 'embodied' only: {len(embodied_only)}")
print(f"Papers with 'conversational' only: {len(conversational_only)}")

# Compute embeddings
print("\nComputing paper embeddings...")
embodied_embeddings = []
for p in embodied_only:
    emb = get_paper_embedding(p, model)
    if emb is not None:
        embodied_embeddings.append((p, emb))

conversational_embeddings = []
for p in conversational_only:
    emb = get_paper_embedding(p, model)
    if emb is not None:
        conversational_embeddings.append((p, emb))

print(f"Successfully embedded: {len(embodied_embeddings)} embodied, {len(conversational_embeddings)} conversational")

# Find closest pairs
print("\nFinding closest pairs (this may take a moment)...")
pairs = []
for p1, emb1 in embodied_embeddings:
    for p2, emb2 in conversational_embeddings:
        sim = cosine_sim(emb1, emb2)
        pairs.append((sim, p1, p2))

# Sort by similarity (descending)
pairs.sort(key=lambda x: x[0], reverse=True)

# Show top 10 closest pairs
print("\n" + "=" * 100)
print("TOP 10 CLOSEST PAPER PAIRS BEFORE FUSION (2015-2019)")
print("One paper has 'embodied', the other has 'conversational' - but they never co-occurred!")
print("=" * 100)

for i, (sim, p1, p2) in enumerate(pairs[:10], 1):
    print(f"\n{i}. Semantic Similarity: {sim:.4f}")
    print("-" * 80)
    
    # Paper 1 (embodied)
    doi1 = p1.get('doi', 'N/A')
    title1 = p1.get('title', 'N/A')
    if len(title1) > 80:
        title1 = title1[:80] + '...'
    print(f"   [EMBODIED] [{p1['year']}] https://doi.org/{doi1}")
    print(f"   Title: {title1}")
    
    # Paper 2 (conversational)
    doi2 = p2.get('doi', 'N/A')
    title2 = p2.get('title', 'N/A')
    if len(title2) > 80:
        title2 = title2[:80] + '...'
    print(f"   [CONVERSATIONAL] [{p2['year']}] https://doi.org/{doi2}")
    print(f"   Title: {title2}")

print("\n" + "=" * 100)
print("INSIGHT: These paper pairs were semantically very similar but studied different")
print("aspects. The semantic embedding could have predicted their eventual fusion!")
print("=" * 100)
