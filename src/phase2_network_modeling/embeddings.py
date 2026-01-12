"""Embedding helpers for Phase 2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from embeddings.compute_embeddings import compute_paper_embeddings, save_embeddings


def build_paper_index(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Create a lightweight index for sampled papers."""
    index: List[Dict[str, Any]] = []
    for idx, paper in enumerate(papers):
        primary_location = paper.get("primary_location") or {}
        index.append(
            {
                "index": idx,
                "id": paper.get("id"),
                "doi": paper.get("doi"),
                "title": paper.get("title"),
                "venue": paper.get("venue"),
                "publication_year": paper.get("publication_year"),
                "source_id": paper.get("source_id"),
                "source_name": primary_location.get("source"),
                "topics": paper.get("topics"),
                "concepts": paper.get("concepts"),
            }
        )
    return index


def save_paper_index(index: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


def compute_and_save_embeddings(
    papers: List[Dict[str, Any]],
    *,
    output_path: Path,
    model_name: str,
    task_type: str,
    batch_size: int,
    max_retries: int,
    initial_delay: float,
) -> np.ndarray:
    """Compute embeddings and persist to disk."""
    embeddings = compute_paper_embeddings(
        papers,
        model_name=model_name,
        task_type=task_type,
        batch_size=batch_size,
        max_retries=max_retries,
        initial_delay=initial_delay,
    )
    save_embeddings(embeddings, output_path)
    return embeddings


__all__ = ["build_paper_index", "save_paper_index", "compute_and_save_embeddings"]
