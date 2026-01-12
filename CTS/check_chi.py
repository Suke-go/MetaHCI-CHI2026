"""Search all CHI-related sources from OpenAlex."""
import requests

print("=== Searching for CHI sources ===\n")

# Search multiple terms
searches = [
    "CHI Conference Human Factors",
    "Conference Human Factors Computing",
    "CHI proceedings",
]

all_sources = {}
for term in searches:
    r = requests.get(f'https://api.openalex.org/sources?search={term}&per_page=20')
    sources = r.json().get('results', [])
    for s in sources:
        sid = s.get('id')
        if sid not in all_sources:
            all_sources[sid] = s

# Sort by works count
sorted_sources = sorted(all_sources.values(), key=lambda x: x.get('works_count', 0), reverse=True)

print("Sources found (sorted by works count):")
print("-" * 80)
total_chi_works = 0
for s in sorted_sources[:20]:
    name = s.get('display_name', '')
    if 'CHI' in name or 'Human Factors' in name or 'Human factors' in name:
        wc = s.get('works_count', 0)
        total_chi_works += wc
        print(f"{s.get('id')}: {wc:>6} works | {name[:70]}")

print("-" * 80)
print(f"Total estimated CHI works: {total_chi_works}")

# Also try concept-based search
print("\n=== Checking via concept search ===")
r = requests.get('https://api.openalex.org/works?filter=concepts.id:C41008148&per_page=1')  # Computer Science
print(f"Works with Computer Science concept: {r.json().get('meta', {}).get('count', 0)}")
