"""
List Top 20 Supporting Papers for the 2024 "Subject Loop".

This script scans the 2024 corpus for papers that heavily use the 
cycle vocabulary causing the topological shift.
"""

import json
from pathlib import Path
from collections import Counter

def list_supporting_papers(corpus_path: Path, output_file: Path):
    # The robust 2024 cycle words identified in the previous step
    # "male" <-> "rated" <-> "responded" <-> "interacted" <-> "exposed" <-> "prompted" <-> ...
    cycle_vocab = {
        "male", "rated", "responded", "interacted", "exposed", 
        "prompted", "attempted", "looked", "examined", "reviewed", 
        "randomly", "participants" # Adding participants as it's implied context
    }
    
    # Paper scoring
    scored_papers = []
    
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                paper = json.loads(line)
            except:
                continue
                
            # Construct text from Title + Abstract
            text = (paper.get("title", "") + " " + paper.get("abstract", "")).lower()
            
            # Count matches
            matches = [w for w in cycle_vocab if w in text]
            score = len(set(matches)) # Unique matches count more
            
            if score >= 2: # Minimum threshold
                scored_papers.append({
                    "title": paper.get("title", "Unknown"),
                    "venue": paper.get("venue", "Unknown"),
                    "score": score,
                    "matches": matches,
                    "doi": paper.get("doi", "")
                })
    
    # Sort by score (descending)
    scored_papers.sort(key=lambda x: x["score"], reverse=True)
    
    # Output Top 20
    print(f"\n--- TOP 20 SUPPORTING PAPERS FOR 2024 SUBJECT LOOP ---")
    print(f"Cycle Vocab: {sorted(list(cycle_vocab))}\n")
    
    with open(output_file, "w", encoding="utf-8") as out:
        out.write("# Top 20 Supporting Papers for 2024 'Subject Loop'\n\n")
        out.write(f"**Vocab:** {', '.join(sorted(list(cycle_vocab)))}\n\n")
        out.write("| Rank | Score | Venue | Title | Matched Words |\n")
        out.write("|---|---|---|---|---|\n")
        
        for i, p in enumerate(scored_papers[:20]):
            matches_str = ", ".join(sorted(list(set(p['matches']))))
            print(f"{i+1}. [{p['venue']}] {p['title']} (Matches: {len(set(p['matches']))})")
            out.write(f"| {i+1} | {p['score']} | {p['venue']} | {p['title']} | {matches_str} |\n")

if __name__ == "__main__":
    corpus_path = Path("data/raw/by_year/2024.jsonl")
    output_file = Path("results/supporting_papers_2024_subject_loop.md")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    if corpus_path.exists():
        list_supporting_papers(corpus_path, output_file)
    else:
        print(f"Corpus file not found: {corpus_path}")
