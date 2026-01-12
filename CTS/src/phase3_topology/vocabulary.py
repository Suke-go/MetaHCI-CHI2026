"""Year-Closed Vocabulary for Forensic Atlas.

Ensures all terms used in topology come from the target year's corpus.
Zombies (terms not in V_year) trigger assertion errors.
"""

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

from src.phase3_topology.terms_cleaning import (
    canonicalize_term,
    is_concept,
    CanonicalizeReport,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# Year-Closed Vocabulary
# ============================================================

def load_year_papers(year: int, data_dir: Path = Path("data/raw/by_year")) -> list[dict]:
    """Load all papers for a given year from JSONL."""
    jsonl_path = data_dir / f"{year}.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Year data not found: {jsonl_path}")
    
    papers = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                papers.append(json.loads(line))
    
    logger.info(f"Loaded {len(papers)} papers for year {year}")
    return papers


def extract_keyphrases_from_paper(paper: dict) -> list[str]:
    """Extract keyphrases from a paper's keywords and abstract.
    
    Uses author-provided keywords and simple noun-phrase extraction.
    """
    keyphrases = []
    
    # Author keywords
    if "keywords" in paper and paper["keywords"]:
        kws = paper["keywords"]
        if isinstance(kws, str):
            # Split by comma or semicolon
            kws = [k.strip() for k in kws.replace(";", ",").split(",")]
        keyphrases.extend(kws)
    
    return keyphrases


def build_year_vocab(
    year: int,
    min_df: Optional[int] = None,
    data_dir: Path = Path("data/raw/by_year"),
) -> tuple[set[str], dict[str, int], CanonicalizeReport]:
    """Build year-closed vocabulary from paper keyphrases.
    
    Args:
        year: Target year
        min_df: Minimum document frequency. If None, uses adaptive: max(3, 0.01 * n_papers)
        data_dir: Path to year JSONL files
        
    Returns:
        (V_year, df_counts, report)
        - V_year: Set of valid concept terms for this year
        - df_counts: Document frequency for each term
        - report: Canonicalization audit report
    """
    papers = load_year_papers(year, data_dir)
    n_papers = len(papers)
    
    # Adaptive min_df
    if min_df is None:
        min_df = max(3, int(0.005 * n_papers))
    logger.info(f"Using min_df={min_df} for {n_papers} papers")
    
    # Count document frequency
    df_counter = Counter()
    report = CanonicalizeReport()
    
    for paper in papers:
        keyphrases = extract_keyphrases_from_paper(paper)
        seen_in_doc = set()
        
        for kp in keyphrases:
            canonical = canonicalize_term(kp, report)
            if canonical and is_concept(canonical):
                if canonical not in seen_in_doc:
                    df_counter[canonical] += 1
                    seen_in_doc.add(canonical)
    
    # Filter by min_df
    V_year = {term for term, df in df_counter.items() if df >= min_df}
    
    logger.info(f"V_{year}: {len(V_year)} concepts (from {len(df_counter)} unique terms, min_df={min_df})")
    
    return V_year, dict(df_counter), report


def build_term_to_papers(
    year: int,
    V_year: set[str],
    data_dir: Path = Path("data/raw/by_year"),
) -> dict[str, set[str]]:
    """Build inverted index: term -> set of paper_ids.
    
    Only includes terms in V_year (year-closed).
    """
    papers = load_year_papers(year, data_dir)
    term_to_papers = {}
    
    for paper in papers:
        paper_id = paper.get("key", paper.get("doi", "unknown"))
        keyphrases = extract_keyphrases_from_paper(paper)
        
        for kp in keyphrases:
            canonical = canonicalize_term(kp)
            if canonical and canonical in V_year:
                if canonical not in term_to_papers:
                    term_to_papers[canonical] = set()
                term_to_papers[canonical].add(paper_id)
    
    return term_to_papers


# ============================================================
# Zombie Assertion Gate
# ============================================================

class ZombieTermError(Exception):
    """Raised when zombie terms (not in V_year) are detected."""
    pass


def assert_year_closed(
    terms: Iterable[str],
    V_year: set[str],
    context: str = "unknown",
) -> None:
    """Assert all terms are in year-closed vocabulary.
    
    Raises ZombieTermError if any term is not in V_year.
    """
    terms_set = set(terms)
    zombies = terms_set - V_year
    
    if zombies:
        logger.error(f"[{context}] Zombie terms detected: {zombies}")
        raise ZombieTermError(
            f"[{context}] {len(zombies)} zombie terms not in V_year: "
            f"{list(zombies)[:10]}{'...' if len(zombies) > 10 else ''}"
        )


def filter_to_year_vocab(
    terms: list[str],
    V_year: set[str],
    log_dropped: bool = True,
) -> list[str]:
    """Filter terms to year-closed vocabulary (non-asserting).
    
    Use this for soft filtering; use assert_year_closed for hard gates.
    """
    result = []
    dropped = []
    
    for term in terms:
        if term in V_year:
            result.append(term)
        else:
            dropped.append(term)
    
    if log_dropped and dropped:
        logger.warning(f"Dropped {len(dropped)} terms not in V_year: {dropped[:5]}...")
    
    return result


# ============================================================
# Testing
# ============================================================

if __name__ == "__main__":
    import sys
    
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    
    print(f"=== Building V_{year} ===")
    V_year, df_counts, report = build_year_vocab(year)
    
    print(f"\nTop 20 concepts by df:")
    for term, df in sorted(df_counts.items(), key=lambda x: -x[1])[:20]:
        in_vocab = "[Y]" if term in V_year else "[N]"
        print(f"  {in_vocab} {term:30} df={df}")
    
    print(f"\nCanonicalizeReport:")
    for k, v in report.to_dict().items():
        if k != "sample_dropped":
            print(f"  {k}: {v}")
    
    print(f"\nTotal concepts in V_{year}: {len(V_year)}")
    
    # Test zombie assertion
    print("\n=== Zombie Gate Test ===")
    try:
        assert_year_closed(["privacy_label", "zombie_term_xyz"], V_year, "test")
    except ZombieTermError as e:
        print(f"  Caught expected error: {e}")
