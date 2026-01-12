"""Create yearly corpus files from harvested paper data.

Usage:
    python -m src.phase1_collection.create_corpus
"""

import argparse
import json
from pathlib import Path

from .preprocessor import TextNormalizer, create_compass_corpus


def create_corpus_from_jsonl(input_dir: Path, output_dir: Path):
    """Create text corpus from harvested JSONL files.
    
    Args:
        input_dir: Directory containing by_year/*.jsonl files
        output_dir: Directory to save corpus files
    """
    normalizer = TextNormalizer(lowercase=True, remove_latex=True)
    by_year_dir = input_dir / "by_year"
    
    if not by_year_dir.exists():
        raise FileNotFoundError(f"Directory not found: {by_year_dir}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    year_counts = {}
    
    # Process each year file
    for year_file in sorted(by_year_dir.glob("*.jsonl")):
        year = int(year_file.stem)
        output_file = output_dir / f"{year}.txt"
        
        doc_count = 0
        with open(year_file, "r", encoding="utf-8") as f_in, \
             open(output_file, "w", encoding="utf-8") as f_out:
            
            for line in f_in:
                paper = json.loads(line)
                
                # Get title and abstract
                title = paper.get("title", "") or ""
                abstract = paper.get("abstract", "") or ""
                
                # Normalize
                title_norm = normalizer.normalize(title)
                abstract_norm = normalizer.normalize(abstract)
                
                # Combine and write
                text = f"{title_norm} {abstract_norm}".strip()
                if text:
                    f_out.write(text + "\n")
                    doc_count += 1
        
        year_counts[year] = doc_count
        print(f"Year {year}: {doc_count} documents")
    
    # Create compass corpus (all years concatenated)
    compass_path = output_dir / "compass.txt"
    total = create_compass_corpus(output_dir, compass_path)
    
    print(f"\nTotal: {total} documents")
    print(f"Corpus files saved to: {output_dir}")
    print(f"Compass corpus: {compass_path}")
    
    return year_counts


def main():
    parser = argparse.ArgumentParser(description="Create text corpus from harvested papers")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw"),
        help="Input directory containing by_year/*.jsonl files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/corpus"),
        help="Output directory for corpus files",
    )
    
    args = parser.parse_args()
    create_corpus_from_jsonl(args.input, args.output)


if __name__ == "__main__":
    main()
