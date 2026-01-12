"""Witness Index for Forensic Atlas.

Builds inverted index from abstracts (not just keywords) for auditable witness evidence.
Includes snippet extraction for CHI-level auditability.
"""

import json
import logging
import re
from pathlib import Path
from typing import Optional

from src.phase3_topology.terms_cleaning import canonicalize_term, is_concept, ALIAS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# Text Processing
# ============================================================

def split_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    # Simple sentence splitter (handles common cases)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def find_term_in_text(term: str, text: str) -> bool:
    """Check if term appears in text with word boundary."""
    # Handle multi-word terms
    pattern = r'\b' + re.escape(term.replace('_', ' ')) + r'\b'
    if re.search(pattern, text, re.IGNORECASE):
        return True
    
    # Also check underscore version
    pattern = r'\b' + re.escape(term) + r'\b'
    if re.search(pattern, text, re.IGNORECASE):
        return True
    
    # Check aliases
    for alias, canonical in ALIAS.items():
        if canonical == term:
            alias_pattern = r'\b' + re.escape(alias.replace('_', ' ')) + r'\b'
            if re.search(alias_pattern, text, re.IGNORECASE):
                return True
    
    return False


def extract_snippet(term_u: str, term_v: str, sentences: list[str]) -> Optional[str]:
    """Extract best snippet containing both terms."""
    # First, try to find a sentence with both terms
    for sentence in sentences:
        if find_term_in_text(term_u, sentence) and find_term_in_text(term_v, sentence):
            return sentence[:200] + "..." if len(sentence) > 200 else sentence
    
    # If not found, try adjacent sentences
    for i, sentence in enumerate(sentences):
        if find_term_in_text(term_u, sentence):
            # Check next sentence for term_v
            if i + 1 < len(sentences) and find_term_in_text(term_v, sentences[i + 1]):
                combined = sentence + " " + sentences[i + 1]
                return combined[:250] + "..." if len(combined) > 250 else combined
    
    return None


# ============================================================
# Witness Index Builder
# ============================================================

def build_witness_index(
    year: int,
    V_year: set[str],
    data_dir: Path = Path("data/raw/by_year"),
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, list[str]]]:
    """Build witness index from abstracts.
    
    Returns:
        (term_to_papers, paper_to_terms, paper_sentences)
    """
    jsonl_path = data_dir / f"{year}.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL not found: {jsonl_path}")
    
    term_to_papers = {term: set() for term in V_year}
    paper_to_terms = {}
    paper_sentences = {}
    
    papers_processed = 0
    terms_found = 0
    
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            
            paper = json.loads(line)
            paper_id = paper.get("key", paper.get("doi", "unknown"))
            abstract = paper.get("abstract", "")
            
            if not abstract:
                continue
            
            papers_processed += 1
            
            # Split into sentences
            sentences = split_sentences(abstract)
            paper_sentences[paper_id] = sentences
            
            # Find concepts in abstract
            found_terms = set()
            abstract_lower = abstract.lower()
            
            for term in V_year:
                if find_term_in_text(term, abstract_lower):
                    found_terms.add(term)
                    term_to_papers[term].add(paper_id)
                    terms_found += 1
            
            paper_to_terms[paper_id] = found_terms
    
    # Clean up empty entries
    term_to_papers = {t: p for t, p in term_to_papers.items() if p}
    
    logger.info(f"Processed {papers_processed} papers with abstracts")
    logger.info(f"Found {len(term_to_papers)} concepts with witnesses")
    logger.info(f"Total term-paper pairs: {terms_found}")
    
    return term_to_papers, paper_to_terms, paper_sentences


def get_edge_witnesses(
    u: str, 
    v: str, 
    term_to_papers: dict[str, set[str]],
    paper_sentences: dict[str, list[str]],
    max_witnesses: int = 5,
) -> list[dict]:
    """Get witness papers for an edge with snippets.
    
    Returns list of {paper_id, snippet, has_both_in_same_sentence}
    """
    papers_u = term_to_papers.get(u, set())
    papers_v = term_to_papers.get(v, set())
    witness_papers = papers_u & papers_v
    
    witnesses = []
    for paper_id in list(witness_papers)[:max_witnesses * 2]:  # Get more, then filter
        sentences = paper_sentences.get(paper_id, [])
        snippet = extract_snippet(u, v, sentences)
        
        if snippet:
            witnesses.append({
                "paper_id": paper_id,
                "snippet": snippet,
                "same_sentence": u in snippet.lower() and v in snippet.lower(),
            })
    
    # Sort by same_sentence (prefer co-occurrence in same sentence)
    witnesses.sort(key=lambda x: -x["same_sentence"])
    return witnesses[:max_witnesses]


def compute_bridge_score(
    paper_id: str,
    stable_edges: list[tuple[str, str]],
    paper_to_terms: dict[str, set[str]],
) -> int:
    """Count how many stable edges a paper supports."""
    terms = paper_to_terms.get(paper_id, set())
    score = 0
    for u, v in stable_edges:
        if u in terms and v in terms:
            score += 1
    return score


# ============================================================
# Testing
# ============================================================

if __name__ == "__main__":
    from src.phase3_topology.vocabulary import build_year_vocab
    
    year = 2024
    
    # Build V_year
    V_year, df_counts, _ = build_year_vocab(year, min_df=3)
    print(f"V_{year}: {len(V_year)} concepts")
    
    # Build witness index
    print("\nBuilding witness index from abstracts...")
    term_to_papers, paper_to_terms, paper_sentences = build_witness_index(year, V_year)
    
    print(f"\nConcepts with witnesses: {len(term_to_papers)}")
    print(f"Papers with terms: {len(paper_to_terms)}")
    
    # Test with top edges from previous run
    test_edges = [
        ("empathy", "trust"),
        ("ai", "trust"),
        ("embodiment", "gender"),
        ("gamification", "learning"),
        ("ai", "creativity"),
    ]
    
    print("\n=== Witness Check ===")
    for u, v in test_edges:
        witnesses = get_edge_witnesses(u, v, term_to_papers, paper_sentences)
        print(f"\n{u}--{v}: {len(witnesses)} witnesses")
        for w in witnesses[:2]:
            print(f"  [{w['paper_id'][:30]}...]")
            print(f"    \"{w['snippet'][:100]}...\"")
