"""
Show detailed evidence for embodied x conversational fusion pair.
Displays papers from BEFORE fusion (each term separately) and AFTER fusion (both together).
"""

import json
from pathlib import Path

data_dir = Path('data/raw/by_year')

# Load papers for past and future windows
papers_past = []
papers_future = []

for year in range(2015, 2020):
    path = data_dir / f'{year}.jsonl'
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    p['year'] = year
                    papers_past.append(p)

for year in range(2020, 2025):
    path = data_dir / f'{year}.jsonl'
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    p['year'] = year
                    papers_future.append(p)

def contains_term(paper, term):
    text = ''
    text += paper.get('title', '').lower() + ' '
    text += paper.get('abstract', '').lower() + ' '
    kw = paper.get('author_keywords', [])
    if isinstance(kw, list):
        text += ' '.join(kw).lower()
    return term in text

# Find papers
embodied_only_past = [p for p in papers_past if contains_term(p, 'embodied') and not contains_term(p, 'conversational')]
conversational_only_past = [p for p in papers_past if contains_term(p, 'conversational') and not contains_term(p, 'embodied')]
fusion_future = [p for p in papers_future if contains_term(p, 'embodied') and contains_term(p, 'conversational')]

print('=' * 90)
print('[BEFORE FUSION] 2015-2019: Papers with "embodied" only (no conversational) - Top 3')
print('=' * 90)
for p in embodied_only_past[:3]:
    doi = p.get('doi', 'N/A')
    title = p.get('title', 'N/A')
    if len(title) > 70:
        title = title[:70] + '...'
    print(f"[{p['year']}] https://doi.org/{doi}")
    print(f"  Title: {title}")
    print()

print('=' * 90)
print('[BEFORE FUSION] 2015-2019: Papers with "conversational" only (no embodied) - Top 3')
print('=' * 90)
for p in conversational_only_past[:3]:
    doi = p.get('doi', 'N/A')
    title = p.get('title', 'N/A')
    if len(title) > 70:
        title = title[:70] + '...'
    print(f"[{p['year']}] https://doi.org/{doi}")
    print(f"  Title: {title}")
    print()

print('=' * 90)
print('[AFTER FUSION] 2020-2024: Papers with BOTH "embodied" AND "conversational"')
print('=' * 90)
for p in fusion_future:
    doi = p.get('doi', 'N/A')
    title = p.get('title', 'N/A')
    if len(title) > 70:
        title = title[:70] + '...'
    print(f"[{p['year']}] https://doi.org/{doi}")
    print(f"  Title: {title}")
    print()

print('=' * 90)
print('STATISTICS')
print('=' * 90)
print(f"Past (2015-2019) 'embodied' only: {len(embodied_only_past)} papers")
print(f"Past (2015-2019) 'conversational' only: {len(conversational_only_past)} papers")
print(f"Future (2020-2024) BOTH terms: {len(fusion_future)} papers (FUSION!)")
