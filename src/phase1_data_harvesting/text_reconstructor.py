"""Reconstruct abstract text from OpenAlex inverted indexes."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Any


def rebuild_openalex_abstract(abstract_index: Optional[Dict[str, List[int]]]) -> Optional[str]:
    """Rebuild abstract text from OpenAlex abstract_inverted_index."""
    if not abstract_index:
        return None
    positions = [pos for occurrences in abstract_index.values() for pos in occurrences]
    if not positions:
        return None
    size = max(positions) + 1
    tokens: List[Optional[str]] = [None] * size
    for word, occurrences in abstract_index.items():
        for pos in occurrences:
            if 0 <= pos < size:
                tokens[pos] = word
    rebuilt = " ".join(token for token in tokens if token)
    return rebuilt or None


def rebuild_abstract(abstract_index: Optional[Dict[str, List[int]]]) -> Optional[str]:
    """Alias kept for compatibility with earlier tests."""
    return rebuild_openalex_abstract(abstract_index)


def reconstruct_texts(papers: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Populate missing abstracts using available inverted indexes."""
    reconstructed: List[Dict[str, Any]] = []
    for paper in papers:
        if paper.get("abstract"):
            reconstructed.append(paper)
            continue
        abstract_index = paper.get("abstract_inverted_index")
        abstract_text = rebuild_openalex_abstract(abstract_index)
        if abstract_text:
            updated = dict(paper)
            updated["abstract"] = abstract_text
            reconstructed.append(updated)
        else:
            reconstructed.append(paper)
    return reconstructed


__all__ = ["rebuild_openalex_abstract", "rebuild_abstract", "reconstruct_texts"]
