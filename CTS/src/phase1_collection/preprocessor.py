"""Text preprocessing utilities for scientific literature.

Handles LaTeX decoding, text normalization, and corpus creation.
"""

import re
import unicodedata
from pathlib import Path
from typing import Iterator, Optional

# Optional: bibtexparser v2 for LaTeX decoding
try:
    import bibtexparser
    from bibtexparser import middlewares as mw
    HAS_BIBTEXPARSER = True
except ImportError:
    HAS_BIBTEXPARSER = False


class TextNormalizer:
    """Normalize scientific text for NLP processing."""
    
    # Common LaTeX escape sequences
    LATEX_REPLACEMENTS = {
        r"\\&": "&",
        r"\\_": "_",
        r"\\%": "%",
        r"\\$": "$",
        r"\\#": "#",
        r"\\{": "{",
        r"\\}": "}",
        r"\\~": "~",
        r"\\^": "^",
        r"\\textasciitilde": "~",
        r"\\textemdash": "—",
        r"\\textendash": "–",
        r"\\'e": "é",
        r"\\'a": "á",
        r'\\"o': "ö",
        r'\\"u': "ü",
        r'\\"a': "ä",
        r"\\ss": "ß",
        r"\\c{c}": "ç",
        r"\\alpha": "α",
        r"\\beta": "β",
        r"\\gamma": "γ",
        r"\\delta": "δ",
        r"\\epsilon": "ε",
        r"\\theta": "θ",
        r"\\lambda": "λ",
        r"\\mu": "μ",
        r"\\pi": "π",
        r"\\sigma": "σ",
        r"\\omega": "ω",
    }
    
    # Pattern for remaining LaTeX commands
    LATEX_COMMAND_PATTERN = re.compile(r"\\[a-zA-Z]+\{([^}]*)\}|\\[a-zA-Z]+")
    
    # Pattern for HTML entities
    HTML_ENTITY_PATTERN = re.compile(r"&[a-zA-Z]+;|&#\d+;")
    
    def __init__(self, lowercase: bool = True, remove_latex: bool = True):
        """Initialize normalizer.
        
        Args:
            lowercase: Convert text to lowercase
            remove_latex: Remove LaTeX commands
        """
        self.lowercase = lowercase
        self.remove_latex = remove_latex
        
    def normalize(self, text: str) -> str:
        """Normalize text string.
        
        Args:
            text: Input text
            
        Returns:
            Normalized text
        """
        if not text:
            return ""
            
        # Unicode normalization (NFC form)
        text = unicodedata.normalize("NFC", text)
        
        # Replace known LaTeX sequences
        for latex, replacement in self.LATEX_REPLACEMENTS.items():
            text = text.replace(latex, replacement)
            
        # Remove remaining LaTeX commands
        if self.remove_latex:
            # Extract content from \command{content}
            text = self.LATEX_COMMAND_PATTERN.sub(r"\1", text)
            
        # Remove HTML entities (common in API responses)
        text = self.HTML_ENTITY_PATTERN.sub(" ", text)
        
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()
        
        # Lowercase
        if self.lowercase:
            text = text.lower()
            
        return text
    
    def normalize_paper(self, paper: dict) -> dict:
        """Normalize text fields in a paper dictionary.
        
        Args:
            paper: Paper dictionary with title, abstract, etc.
            
        Returns:
            Paper with normalized text fields
        """
        result = paper.copy()
        
        # Normalize title
        if "title" in result and result["title"]:
            result["title_normalized"] = self.normalize(result["title"])
            
        # Normalize abstract
        if "abstract" in result and result["abstract"]:
            result["abstract_normalized"] = self.normalize(result["abstract"])
            
        return result


def create_yearly_corpus(
    papers: Iterator[dict],
    output_dir: Path,
    normalizer: Optional[TextNormalizer] = None,
) -> dict[int, int]:
    """Create text corpus files organized by year.
    
    Args:
        papers: Iterator of paper dictionaries
        output_dir: Directory to save corpus files
        normalizer: Text normalizer (default: new instance)
        
    Returns:
        Dictionary mapping year to document count
    """
    if normalizer is None:
        normalizer = TextNormalizer()
        
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Group papers by year and write
    year_files = {}
    year_counts = {}
    
    for paper in papers:
        year = paper.get("publication_year")
        if not year:
            continue
            
        # Get or create file handle
        if year not in year_files:
            year_path = output_dir / f"{year}.txt"
            year_files[year] = open(year_path, "w", encoding="utf-8")
            year_counts[year] = 0
            
        # Normalize and write
        paper = normalizer.normalize_paper(paper)
        
        # Combine title and abstract
        title = paper.get("title_normalized", "")
        abstract = paper.get("abstract_normalized", "")
        
        if title or abstract:
            text = f"{title} {abstract}".strip()
            year_files[year].write(text + "\n")
            year_counts[year] += 1
            
    # Close all files
    for f in year_files.values():
        f.close()
        
    return year_counts


def create_compass_corpus(
    corpus_dir: Path,
    output_path: Path,
    years: Optional[list[int]] = None,
) -> int:
    """Create compass corpus by concatenating all yearly corpora.
    
    Args:
        corpus_dir: Directory containing yearly corpus files
        output_path: Path to output compass corpus
        years: Specific years to include (None for all)
        
    Returns:
        Total number of documents in compass corpus
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Find all year files
    year_files = sorted([f for f in corpus_dir.glob("*.txt") if f.name != "compass.txt" and f != output_path])
    
    if years:
        year_files = [f for f in year_files if int(f.stem) in years]
        
    total_docs = 0
    
    with open(output_path, "w", encoding="utf-8") as out:
        for year_file in year_files:
            with open(year_file, "r", encoding="utf-8") as f:
                for line in f:
                    out.write(line)
                    total_docs += 1
                    
    print(f"Created compass corpus with {total_docs} documents: {output_path}")
    return total_docs
