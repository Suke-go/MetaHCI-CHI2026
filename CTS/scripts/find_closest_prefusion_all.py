"""
Find closest paper pairs BEFORE fusion for multiple fusion pairs.
Focus on moderate similarity range (70-85%) that shows "hidden bridges".
"""

import json
from pathlib import Path
from gensim.models import Word2Vec
import numpy as np
import csv

# More diverse fusion pairs from temporal_fusion_pairs.csv
FUSION_PAIRS = [
    # ZERO->FUSION pairs (most interesting)
    ('embodied', 'conversational'),
    ('privacy', 'algorithmic'),
    ('food', 'electronic'),
    
    # BREAKTHROUGH pairs
    ('audio', 'multimodal'),
    ('cognitive', 'conversational'),
    ('showed', 'observed'),
    
    # Other interesting pairs
    ('learning', 'fabrication'),
    ('games', 'platforms'),
    ('dynamic', 'multimodal'),
    ('communication', 'writing'),
    ('individuals', 'developers'),
    ('practical', 'quantitative'),
]

# Similarity range (moderate - more interesting discoveries)
MIN_SIM = 0.70
MAX_SIM = 0.88

# Load Word2Vec model
model_path = Path('models/slices/2019.model')
print(f"Loading Word2Vec model from {model_path}...")
model = Word2Vec.load(str(model_path))

data_dir = Path('data/raw/by_year')

# Load papers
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

print(f"Loaded {len(papers_past)} papers from 2015-2019")
print(f"Finding pairs with similarity {MIN_SIM:.0%} - {MAX_SIM:.0%} (moderate range)")

def contains_term(paper, term):
    text = ''
    text += paper.get('title', '').lower() + ' '
    text += paper.get('abstract', '').lower() + ' '
    kw = paper.get('author_keywords', [])
    if isinstance(kw, list):
        text += ' '.join(kw).lower()
    return term in text

def get_paper_embedding(paper, model):
    text = ''
    text += paper.get('title', '').lower() + ' '
    text += paper.get('abstract', '').lower() + ' '
    kw = paper.get('author_keywords', [])
    if isinstance(kw, list):
        text += ' '.join(kw).lower()
    
    words = text.split()
    vectors = [model.wv[w] for w in words if w in model.wv]
    
    if vectors:
        return np.mean(vectors, axis=0)
    return None

def cosine_sim(v1, v2):
    norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))

all_results = []

for term1, term2 in FUSION_PAIRS:
    print(f"\n{'='*80}")
    print(f"Analyzing: {term1} x {term2}")
    print('='*80)
    
    term1_only = [p for p in papers_past if contains_term(p, term1) and not contains_term(p, term2)]
    term2_only = [p for p in papers_past if contains_term(p, term2) and not contains_term(p, term1)]
    
    if len(term1_only) == 0 or len(term2_only) == 0:
        print(f"  Skipping: {term1}={len(term1_only)}, {term2}={len(term2_only)}")
        continue
    
    print(f"  '{term1}' only: {len(term1_only)} papers")
    print(f"  '{term2}' only: {len(term2_only)} papers")
    
    term1_emb = [(p, get_paper_embedding(p, model)) for p in term1_only]
    term1_emb = [(p, e) for p, e in term1_emb if e is not None]
    
    term2_emb = [(p, get_paper_embedding(p, model)) for p in term2_only]
    term2_emb = [(p, e) for p, e in term2_emb if e is not None]
    
    # Find pairs in moderate similarity range
    pairs = []
    for p1, emb1 in term1_emb:
        for p2, emb2 in term2_emb:
            sim = cosine_sim(emb1, emb2)
            if MIN_SIM <= sim <= MAX_SIM:
                pairs.append((sim, p1, p2))
    
    pairs.sort(key=lambda x: x[0], reverse=True)
    
    print(f"  Found {len(pairs)} pairs in {MIN_SIM:.0%}-{MAX_SIM:.0%} range")
    
    # Show top 2 for this fusion
    for i, (sim, p1, p2) in enumerate(pairs[:2], 1):
        doi1 = p1.get('doi', 'N/A')
        title1 = p1.get('title', 'N/A')[:55]
        doi2 = p2.get('doi', 'N/A')
        title2 = p2.get('title', 'N/A')[:55]
        
        print(f"\n  #{i} Similarity: {sim:.1%}")
        print(f"     [{term1.upper()}] [{p1['year']}] {title1}...")
        print(f"       https://doi.org/{doi1}")
        print(f"     [{term2.upper()}] [{p2['year']}] {title2}...")
        print(f"       https://doi.org/{doi2}")
        
        all_results.append({
            'fusion_pair': f"{term1} x {term2}",
            'similarity': round(sim, 4),
            'term1': term1,
            'paper1_year': p1['year'],
            'paper1_doi': doi1,
            'paper1_title': p1.get('title', 'N/A'),
            'term2': term2,
            'paper2_year': p2['year'],
            'paper2_doi': doi2,
            'paper2_title': p2.get('title', 'N/A'),
        })

# Export
output_path = Path('results/prefusion_moderate_similarity.csv')
with open(output_path, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=[
        'fusion_pair', 'similarity', 'term1', 'paper1_year', 'paper1_doi', 'paper1_title',
        'term2', 'paper2_year', 'paper2_doi', 'paper2_title'
    ])
    writer.writeheader()
    writer.writerows(all_results)

print(f"\n\n{'='*80}")
print(f"Exported {len(all_results)} pairs to: {output_path}")
print(f"These represent 'hidden bridges' - semantically related but not co-occurring")
print('='*80)
