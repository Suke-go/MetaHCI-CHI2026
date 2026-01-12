"""Citation scaffold construction for Phase 2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def build_citation_edges(
    papers: List[Dict],
    *,
    venue_strata: Optional[Dict[str, str]] = None,
    cross_weight: float = 2.0,
    within_weight: float = 1.0,
) -> List[Dict]:
    """Build citation edges from sampled papers with optional stratum weighting."""
    id_to_index: Dict[str, int] = {}
    for idx, paper in enumerate(papers):
        paper_id = paper.get("id") or paper.get("doi")
        if paper_id:
            id_to_index[str(paper_id)] = idx

    edges: List[Dict] = []
    for source_idx, paper in enumerate(papers):
        source_id = paper.get("id") or paper.get("doi")
        if not source_id:
            continue
        source_venue = paper.get("venue")
        source_stratum = venue_strata.get(source_venue) if venue_strata else None
        for target_id in paper.get("referenced_works") or []:
            target_idx = id_to_index.get(str(target_id))
            if target_idx is None or target_idx == source_idx:
                continue
            target_venue = papers[target_idx].get("venue")
            target_stratum = venue_strata.get(target_venue) if venue_strata else None
            if source_stratum and target_stratum and source_stratum != target_stratum:
                weight = cross_weight
            else:
                weight = within_weight
            edges.append(
                {
                    "source": source_idx,
                    "target": target_idx,
                    "weight": weight,
                }
            )
    return edges


def save_citation_edges(edges: Iterable[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for edge in edges:
            handle.write(json.dumps(edge, ensure_ascii=False))
            handle.write("\n")


__all__ = ["build_citation_edges", "save_citation_edges"]
