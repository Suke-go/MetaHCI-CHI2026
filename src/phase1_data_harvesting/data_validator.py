"""Validation helpers for Phase 1 outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def validate_papers(papers: List[Dict[str, Any]], *, min_abstract_rate: float = 0.8) -> Dict[str, Any]:
    """Validate a list of paper records."""
    total = len(papers)
    with_abstract = sum(1 for paper in papers if paper.get("abstract"))
    abstract_rate = with_abstract / total if total else 0.0
    missing_source = sum(1 for paper in papers if not paper.get("source_id"))

    status = "passed"
    if total == 0:
        status = "failed"
    elif abstract_rate < min_abstract_rate:
        status = "warning"

    return {
        "total_papers": total,
        "papers_with_abstract": with_abstract,
        "abstract_rate": abstract_rate,
        "missing_source_id": missing_source,
        "status": status,
    }


def validate_output_dir(output_dir: Path, *, min_abstract_rate: float = 0.8) -> Dict[str, Any]:
    """Validate JSONL output files in the given directory."""
    output_dir = output_dir.expanduser().resolve()
    paper_files = list(output_dir.glob("papers_*.jsonl"))
    results: Dict[str, Any] = {"files": [], "status": "failed"}

    all_papers: List[Dict[str, Any]] = []
    for file_path in paper_files:
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    all_papers.append(json.loads(line))

    results["files"] = [str(path) for path in paper_files]
    results["summary"] = validate_papers(all_papers, min_abstract_rate=min_abstract_rate)
    results["status"] = results["summary"]["status"]
    return results


__all__ = ["validate_papers", "validate_output_dir"]
