"""Import paper data from local BibTeX files.

This script scans the 'BibTex' directory for .bib files (CHI and UIST),
parses them using bibtexparser, and converts them to the JSONL format
expected by the Phase 2 embedding pipeline.

Usage:
    python -m src.phase1_collection.import_bibtex
"""

import json
import logging
import re
from pathlib import Path
from typing import Iterator

import bibtexparser
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class BibTexImporter:
    """Importer for local BibTeX files."""
    
    def __init__(self, bib_dir: Path, output_dir: Path):
        """Initialize importer.
        
        Args:
            bib_dir: Root directory containing .bib files
            output_dir: Directory to save processed JSONL files
        """
        self.bib_dir = bib_dir
        self.output_dir = output_dir
        
    def find_bib_files(self) -> Iterator[Path]:
        """Recursively find all .bib files."""
        return self.bib_dir.rglob("*.bib")
    
    def parse_venue(self, file_path: Path, entry: dict) -> tuple[str, str]:
        """Determine venue key and name from file path or entry.
        
        Args:
            file_path: Path to the .bib file
            entry: Single BibTeX entry
            
        Returns:
            Tuple of (venue_key, venue_name)
        """
        path_str = str(file_path).lower()
        booktitle = entry.get("booktitle", "").lower()
        series = entry.get("series", "").lower()
        
        # Check explicit keywords
        if "chi" in path_str or "chi" in booktitle or "chi" in series:
            return "chi", "CHI Conference on Human Factors in Computing Systems"
        elif "uist" in path_str or "uist" in booktitle or "uist" in series:
            return "uist", "ACM Symposium on User Interface Software and Technology"
            
        # Fallback based on filename patterns
        if "chi" in file_path.name.lower():
            return "chi", "CHI Conference on Human Factors in Computing Systems"
        if "uist" in file_path.name.lower():
            return "uist", "ACM Symposium on User Interface Software and Technology"
            
        return "other", "Other Conference"

    def convert_entry(self, entry: dict, venue_key: str, venue_name: str) -> dict:
        """Convert BibTeX entry to internal JSON format.
        
        Args:
            entry: BibTeX entry dictionary
            venue_key: Venue identifier
            venue_name: Full venue name
            
        Returns:
            Dictionary in internal format
        """
        # Extract ID (DOI or BibTeX key)
        paper_id = entry.get("doi", entry.get("ID", ""))
        if paper_id.startswith("10."):
            paper_id = f"https://doi.org/{paper_id}"
            
        # Clean abstract (remove LaTeX formatting if needed)
        abstract = entry.get("abstract", "")
        # Basic cleanup: remove braces, TeX commands could be handled here if needed
        abstract = abstract.replace("{", "").replace("}", "").replace("\\", "")
        
        # Keywords
        keywords = entry.get("keywords", "")
        if keywords:
            concept_list = [k.strip() for k in keywords.split(",")]
        else:
            concept_list = []
            
        # Construct concepts structure (simulating OpenAlex)
        concepts = [{"display_name": k, "id": f"C_{k}"} for k in concept_list]

        return {
            "id": paper_id,
            "doi": entry.get("doi"),
            "title": entry.get("title", "").replace("{", "").replace("}", ""),
            "publication_year": int(entry.get("year", 0)) if entry.get("year") else None,
            "abstract": abstract,
            # We store raw abstract, 'abstract_inverted_index' is not needed if we adjust downstream
            "abstract_inverted_index": None, 
            "concepts": concepts,
            "_venue_key": venue_key,
            "_venue_name": venue_name,
            "cited_by_count": 0,  # Not available in standard BibTeX
            "raw_bibtex": entry
        }

    def run(self):
        """Execute the import process."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "by_venue").mkdir(exist_ok=True)
        (self.output_dir / "by_year").mkdir(exist_ok=True)
        
        all_papers = []
        stats = {"files": 0, "papers": 0, "venues": {}, "years": {}}
        
        bib_files = list(self.find_bib_files())
        logger.info(f"Found {len(bib_files)} BibTeX files")
        
        for bib_file in tqdm(bib_files, desc="Processing files"):
            stats["files"] += 1
            
            try:
                with open(bib_file, "r", encoding="utf-8") as f:
                    # bibtexparser 2.0 style
                    try:
                        bib_str = f.read()
                        library = bibtexparser.parse_string(bib_str)
                    except Exception as e:
                       logger.error(f"Error parsing {bib_file}: {e}")
                       continue
                    
                    for entry in library.entries:
                        # Convert 2.0 Entry object to dict for easier handling
                        # Field access depends on specific 2.0 beta version, but usually .fields_dict or direct .get()
                        
                        # Try to get fields as simple dict
                        entry_dict = {}
                        if hasattr(entry, "fields_dict"):
                             for key, field in entry.fields_dict.items():
                                 entry_dict[key] = field.value
                        elif hasattr(entry, "fields"):
                             # Some beta versions use .fields list
                             for field in entry.fields:
                                 entry_dict[field.key] = field.value
                        else:
                             # Fallback or different structure
                             logger.warning(f"Unknown entry structure in {bib_file}")
                             continue

                        # Add ID/key
                        entry_dict["ID"] = entry.key

                        # Skip if no abstract
                        if "abstract" not in entry_dict and not entry_dict.get("title"):
                            continue
                            
                        venue_key, venue_name = self.parse_venue(bib_file, entry_dict)
                        
                        paper = self.convert_entry(entry_dict, venue_key, venue_name)
                        
                        # Validate year
                        if not paper["publication_year"]:
                            # Try to guess from filename (e.g., CHI2021.bib)
                            match = re.search(r"20\d{2}|19\d{2}", bib_file.name)
                            if match:
                                paper["publication_year"] = int(match.group(0))
                            else:
                                continue # Skip if no year
                        
                        all_papers.append(paper)
                        
                        # Update stats
                        stats["papers"] += 1
                        stats["venues"][venue_key] = stats["venues"].get(venue_key, 0) + 1
                        year = paper["publication_year"]
                        stats["years"][year] = stats["years"].get(year, 0) + 1
                        
            except Exception as e:
                logger.error(f"Failed to read {bib_file}: {e}")
                
        # Save combined file
        output_path = self.output_dir / "all_papers.jsonl"
        with open(output_path, "w", encoding="utf-8") as f:
            for paper in all_papers:
                f.write(json.dumps(paper, ensure_ascii=False) + "\n")
                
        # Save separate venue files
        venue_files = {}
        for paper in all_papers:
            vk = paper["_venue_key"]
            if vk not in venue_files:
                venue_files[vk] = open(self.output_dir / "by_venue" / f"{vk}.jsonl", "w", encoding="utf-8")
            venue_files[vk].write(json.dumps(paper, ensure_ascii=False) + "\n")
            
        for f in venue_files.values():
            f.close()

        # Save separate year files
        year_files = {}
        for paper in sorted(all_papers, key=lambda p: p["publication_year"]):
            yr = paper["publication_year"]
            if yr not in year_files:
                year_files[yr] = open(self.output_dir / "by_year" / f"{yr}.jsonl", "w", encoding="utf-8")
            year_files[yr].write(json.dumps(paper, ensure_ascii=False) + "\n")

        for f in year_files.values():
            f.close()
            
        logger.info("Import Complete")
        logger.info(f"Total Papers: {stats['papers']}")
        logger.info(f"Venues: {stats['venues']}")
        
def main():
    bib_dir = Path("../../BibTex")
    output_dir = Path("data/raw")
    
    importer = BibTexImporter(bib_dir, output_dir)
    importer.run()

if __name__ == "__main__":
    main()
