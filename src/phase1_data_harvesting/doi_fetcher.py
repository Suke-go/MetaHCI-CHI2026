"""Fetch OpenAlex works by DOI lists."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import quote

import requests

from .paper_fetcher import build_user_agent, normalise_openalex_record

OPENALEX_WORKS_URL = "https://api.openalex.org/works"


def load_doi_list(path: Path) -> List[str]:
    """Load DOIs from a text file (one DOI per line, # for comments)."""
    if not path.exists():
        return []
    values: List[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        values.append(line)
    seen: set[str] = set()
    deduped: List[str] = []
    for value in values:
        lowered = value.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        deduped.append(value)
    return deduped


def fetch_papers_by_dois(
    dois: Iterable[str],
    *,
    headers: Optional[Dict[str, str]] = None,
    delay: float = 1.0,
    timeout: float = 30.0,
    venue: Optional[str] = None,
    source_id: Optional[str] = None,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
) -> List[Dict]:
    """Fetch OpenAlex works by DOI and normalize them to the Phase 1 schema."""
    records: List[Dict] = []
    headers = headers or {"User-Agent": build_user_agent()}
    for doi in dois:
        identifier = doi.strip()
        if not identifier:
            continue
        if identifier.lower().startswith("http"):
            work_path = quote(identifier, safe=":/")
        else:
            work_path = quote(f"https://doi.org/{identifier}", safe=":/")
        url = f"{OPENALEX_WORKS_URL}/{work_path}"
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f"[warn] OpenAlex DOI lookup failed for {doi}: {exc}", file=sys.stderr)
            time.sleep(max(0.0, delay))
            continue
        payload = response.json() or {}
        record = normalise_openalex_record(payload)
        record["venue"] = venue
        record["source_id"] = record.get("primary_location", {}).get("source_id") or source_id
        year = record.get("publication_year")
        if start_year and (not year or year < start_year):
            time.sleep(max(0.0, delay))
            continue
        if end_year and (not year or year > end_year):
            time.sleep(max(0.0, delay))
            continue
        records.append(record)
        time.sleep(max(0.0, delay))
    return records


__all__ = ["load_doi_list", "fetch_papers_by_dois"]
