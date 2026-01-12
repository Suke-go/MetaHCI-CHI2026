"""Convert BibTeX files to JSONL format for corpus generation.

Reads BibTeX files from multiple venue directories and outputs:
1. by_venue/*.jsonl - Papers grouped by venue
2. by_year/*.jsonl - Papers grouped by year (merged across venues)

Usage:
    python scripts/convert_bibtex_to_jsonl.py
"""

import re
import json
from pathlib import Path
from collections import defaultdict

# BibTeX directory
BIBTEX_DIR = Path("c:/Users/kosuk/WISSpectrrum.github.io/BibTex")
OUTPUT_DIR = Path("data/raw")

# Venue mapping (folder name -> canonical venue name)
VENUE_MAP = {
    "CHI": "CHI",
    "UIST": "UIST",
    "CSCW": "CSCW",
    "DIS": "DIS",
    "TEI": "TEI",
    "ISWC(UbiComp)": "UbiComp",
    "VRST": "VRST",
}


def parse_bibtex_file(filepath: Path) -> list[dict]:
    """Parse a BibTeX file and extract paper metadata."""
    papers = []
    
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    
    # Split into entries (look for @inproceedings, @article, etc.)
    entry_pattern = r'@\w+\s*\{[^@]*'
    entries = re.findall(entry_pattern, content, re.DOTALL)
    
    for entry in entries:
        paper = {}
        
        # Extract key
        key_match = re.match(r'@\w+\s*\{\s*([^,]+)', entry)
        if key_match:
            paper["key"] = key_match.group(1).strip()
        
        # Extract fields
        fields = ["title", "abstract", "author", "year", "booktitle", "doi", "keywords"]
        for field in fields:
            # Match field = {value} or field = "value"
            pattern = rf'{field}\s*=\s*[\{{"](.*?)[\}}"]\s*[,\}}]'
            match = re.search(pattern, entry, re.IGNORECASE | re.DOTALL)
            if match:
                value = match.group(1).strip()
                # Clean up LaTeX artifacts
                value = re.sub(r'\s+', ' ', value)
                value = value.replace('\n', ' ')
                paper[field] = value
        
        # Only keep papers with title
        if paper.get("title"):
            papers.append(paper)
    
    return papers


def extract_year_from_filename(filename: str) -> int:
    """Extract year from filename like 'CHI2020.bib' or 'UIST_2019.bib'."""
    match = re.search(r'(\d{4})', filename)
    if match:
        return int(match.group(1))
    return None


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "by_venue").mkdir(exist_ok=True)
    (OUTPUT_DIR / "by_year").mkdir(exist_ok=True)
    
    all_papers = []
    venue_papers = defaultdict(list)
    year_papers = defaultdict(list)
    
    # Process each venue
    for venue_folder, venue_name in VENUE_MAP.items():
        venue_dir = BIBTEX_DIR / venue_folder
        
        if not venue_dir.exists():
            print(f"Skipping {venue_folder}: directory not found")
            continue
        
        print(f"\n{'='*50}")
        print(f"Processing {venue_name} ({venue_folder})")
        print(f"{'='*50}")
        
        venue_count = 0
        
        # Use rglob to find .bib files recursively (handles nested dirs like CHI/2020/CHI2020.bib)
        for bib_file in sorted(venue_dir.rglob("*.bib")):
            year = extract_year_from_filename(bib_file.name)
            papers = parse_bibtex_file(bib_file)
            
            for paper in papers:
                # Add venue info
                paper["venue"] = venue_name
                
                # Use year from filename if not in BibTeX
                if not paper.get("year") and year:
                    paper["year"] = str(year)
                
                # Try to parse year as int
                try:
                    paper_year = int(paper.get("year", 0))
                except:
                    paper_year = year if year else 0
                
                if paper_year >= 1990 and paper_year <= 2025:
                    all_papers.append(paper)
                    venue_papers[venue_name].append(paper)
                    year_papers[paper_year].append(paper)
                    venue_count += 1
            
            print(f"  {bib_file.name}: {len(papers)} papers (year={year})")
        
        print(f"  Total from {venue_name}: {venue_count}")
    
    # Write by_venue JSONLs
    print(f"\n{'='*50}")
    print("Writing by_venue files...")
    print(f"{'='*50}")
    
    for venue, papers in venue_papers.items():
        output_file = OUTPUT_DIR / "by_venue" / f"{venue.lower()}.jsonl"
        with open(output_file, "w", encoding="utf-8") as f:
            for paper in papers:
                f.write(json.dumps(paper, ensure_ascii=False) + "\n")
        print(f"  {venue}: {len(papers)} papers -> {output_file}")
    
    # Write by_year JSONLs
    print(f"\n{'='*50}")
    print("Writing by_year files...")
    print(f"{'='*50}")
    
    for year in sorted(year_papers.keys()):
        papers = year_papers[year]
        output_file = OUTPUT_DIR / "by_year" / f"{year}.jsonl"
        with open(output_file, "w", encoding="utf-8") as f:
            for paper in papers:
                f.write(json.dumps(paper, ensure_ascii=False) + "\n")
        print(f"  {year}: {len(papers)} papers")
    
    # Write all_papers.jsonl
    all_papers_file = OUTPUT_DIR / "all_papers.jsonl"
    with open(all_papers_file, "w", encoding="utf-8") as f:
        for paper in all_papers:
            f.write(json.dumps(paper, ensure_ascii=False) + "\n")
    
    print(f"\n{'='*50}")
    print("SUMMARY")
    print(f"{'='*50}")
    print(f"Total papers: {len(all_papers)}")
    print(f"Venues: {list(venue_papers.keys())}")
    print(f"Years: {min(year_papers.keys())} - {max(year_papers.keys())}")
    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
