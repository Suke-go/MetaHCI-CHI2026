"""
Extract CCS concepts for embodied x conversational fusion papers.
"""

import json
from pathlib import Path

data_dir = Path('data/raw/by_year')

def contains_term(paper, term):
    text = ''
    text += paper.get('title', '').lower() + ' '
    text += paper.get('abstract', '').lower() + ' '
    kw = paper.get('author_keywords', [])
    if isinstance(kw, list):
        text += ' '.join(kw).lower()
    return term in text

# Load fusion papers (2020-2024)
fusion_papers = []
for year in range(2020, 2025):
    path = data_dir / f'{year}.jsonl'
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    p['year'] = year
                    if contains_term(p, 'embodied') and contains_term(p, 'conversational'):
                        fusion_papers.append(p)

# Load pre-fusion papers (2015-2019)
embodied_only = []
conversational_only = []
for year in range(2015, 2020):
    path = data_dir / f'{year}.jsonl'
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    p['year'] = year
                    if contains_term(p, 'embodied') and not contains_term(p, 'conversational'):
                        embodied_only.append(p)
                    if contains_term(p, 'conversational') and not contains_term(p, 'embodied'):
                        conversational_only.append(p)

print('='*90)
print('CCS CONCEPTS FOR: embodied x conversational')
print('='*90)

print('\n' + '='*90)
print('[FUSION 2020-2024] Papers with BOTH embodied AND conversational')
print('='*90)

for p in fusion_papers:
    title = p.get('title', 'N/A')
    if len(title) > 70:
        title = title[:70] + '...'
    print(f"\n[{p['year']}] {title}")
    print(f"  DOI: https://doi.org/{p.get('doi', 'N/A')}")
    
    # CCS concepts - check various field names
    ccs = p.get('ccs_concepts', p.get('ccs', p.get('concepts', [])))
    if ccs:
        print('  CCS Concepts:')
        for c in ccs[:5]:
            if isinstance(c, dict):
                print(f"    - {c.get('concept', c)}")
            else:
                print(f"    - {c}")
    else:
        # Check all keys to find CCS
        print(f"  Available fields: {list(p.keys())}")

print('\n' + '='*90)
print('[PRE-FUSION 2015-2019] Papers with embodied ONLY (sample)')
print('='*90)

for p in embodied_only[:3]:
    title = p.get('title', 'N/A')
    if len(title) > 70:
        title = title[:70] + '...'
    print(f"\n[{p['year']}] {title}")
    print(f"  DOI: https://doi.org/{p.get('doi', 'N/A')}")
    ccs = p.get('ccs_concepts', p.get('ccs', p.get('concepts', [])))
    if ccs:
        print('  CCS Concepts:')
        for c in ccs[:3]:
            if isinstance(c, dict):
                print(f"    - {c.get('concept', c)}")
            else:
                print(f"    - {c}")
    else:
        print(f"  Available fields: {list(p.keys())}")

print('\n' + '='*90)
print('[PRE-FUSION 2015-2019] Papers with conversational ONLY (sample)')
print('='*90)

for p in conversational_only[:3]:
    title = p.get('title', 'N/A')
    if len(title) > 70:
        title = title[:70] + '...'
    print(f"\n[{p['year']}] {title}")
    print(f"  DOI: https://doi.org/{p.get('doi', 'N/A')}")
    ccs = p.get('ccs_concepts', p.get('ccs', p.get('concepts', [])))
    if ccs:
        print('  CCS Concepts:')
        for c in ccs[:3]:
            if isinstance(c, dict):
                print(f"    - {c.get('concept', c)}")
            else:
                print(f"    - {c}")
    else:
        print(f"  Available fields: {list(p.keys())}")
