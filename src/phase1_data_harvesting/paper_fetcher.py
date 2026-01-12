"""Fetch papers from OpenAlex using resolved source IDs."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency
    tqdm = None

from .text_reconstructor import rebuild_openalex_abstract

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
DEFAULT_PER_PAGE = 200
DEFAULT_TIMEOUT = 30
DEFAULT_DELAY = 1.0


def build_user_agent() -> str:
    base = "WISSpectrrumTDA/0.1"
    email = os.getenv("OPENALEX_EMAIL")
    if email:
        return f"{base} (mailto:{email})"
    return base


def normalise_openalex_record(item: Dict[str, Any]) -> Dict[str, Any]:
    authors: List[Dict[str, Any]] = []
    for authorship in item.get("authorships") or []:
        author = authorship.get("author") or {}
        institutions = [
            inst.get("display_name")
            for inst in authorship.get("institutions") or []
            if inst.get("display_name")
        ]
        authors.append(
            {
                "name": author.get("display_name"),
                "orcid": author.get("orcid"),
                "institutions": institutions or None,
            }
        )

    concepts = [
        concept.get("display_name")
        for concept in item.get("concepts") or []
        if concept.get("display_name")
    ]
    topics = [
        topic.get("display_name")
        for topic in item.get("topics") or []
        if topic.get("display_name")
    ]
    primary_location = item.get("primary_location") or {}
    source = primary_location.get("source") or {}
    host_venue = item.get("host_venue") or {}
    open_access = item.get("open_access") or {}

    return {
        "source": "openalex",
        "id": item.get("id"),
        "doi": item.get("doi"),
        "title": item.get("display_name"),
        "publication_year": item.get("publication_year"),
        "publication_date": item.get("publication_date"),
        "type": item.get("type"),
        "language": item.get("language"),
        "abstract_inverted_index": item.get("abstract_inverted_index"),
        "abstract": rebuild_openalex_abstract(item.get("abstract_inverted_index")),
        "authorships": authors or None,
        "concepts": concepts or None,
        "topics": topics or None,
        "primary_location": {
            "source": source.get("display_name"),
            "source_id": source.get("id"),
            "source_type": source.get("type"),
            "landing_page_url": primary_location.get("landing_page_url")
            or host_venue.get("url"),
            "is_oa": primary_location.get("is_oa"),
        },
        "host_venue": {
            "display_name": host_venue.get("display_name"),
            "publisher": host_venue.get("publisher"),
            "issn": host_venue.get("issn"),
        },
        "open_access": {
            "status": open_access.get("oa_status"),
            "is_oa": open_access.get("is_oa"),
            "oa_url": open_access.get("oa_url"),
        },
        "cited_by_count": item.get("cited_by_count"),
        "relevance_score": item.get("relevance_score"),
        "referenced_works": item.get("referenced_works", []),
    }


def _request_openalex(
    params: Dict[str, Any],
    *,
    headers: Dict[str, str],
    timeout: float,
    max_retries: int = 3,
    delay: float,
) -> Dict[str, Any]:
    attempt = 0
    while True:
        attempt += 1
        try:
            response = requests.get(OPENALEX_WORKS_URL, params=params, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response.json() or {}
        except requests.RequestException:
            if attempt >= max_retries:
                raise
            time.sleep(max(0.0, delay))


def _fetch_openalex_records(
    *,
    source_id: str,
    start_year: int,
    end_year: int,
    headers: Dict[str, str],
    per_page: int,
    timeout: float,
    delay: float,
    max_results: Optional[int] = None,
    progress_label: Optional[str] = None,
) -> List[Dict[str, Any]]:
    cursor = "*"
    previous_cursor: Optional[str] = None
    filters = [
        f"primary_location.source.id:{source_id}",
        f"from_publication_date:{start_year}-01-01",
        f"to_publication_date:{end_year}-12-31",
    ]
    records: List[Dict[str, Any]] = []
    progress_total = max_results or 0
    progress = tqdm(total=progress_total, desc=progress_label) if tqdm and progress_label else None

    while True:
        params = {
            "filter": ",".join(filters),
            "per-page": per_page,
            "cursor": cursor,
        }
        payload = _request_openalex(
            params,
            headers=headers,
            timeout=timeout,
            delay=delay,
        )
        if progress and progress.total == 0:
            total = payload.get("meta", {}).get("count")
            if isinstance(total, int) and total > 0:
                progress.total = min(total, max_results or total)
                progress.refresh()
        results = payload.get("results") or []
        if max_results is not None:
            remaining = max_results - len(records)
            if remaining <= 0:
                break
            records.extend(results[:remaining])
            if progress:
                progress.update(min(len(results), remaining))
            if len(records) >= max_results:
                break
        else:
            records.extend(results)
            if progress:
                progress.update(len(results))

        next_cursor = payload.get("meta", {}).get("next_cursor")
        if not next_cursor or next_cursor == previous_cursor:
            break
        previous_cursor = cursor
        cursor = next_cursor
        time.sleep(max(0.0, delay))

    if progress:
        progress.close()
    return records


def _write_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def fetch_papers_by_source_ids(
    source_ids: List[str],
    start_year: int,
    end_year: int,
    output_dir: Path,
    headers: Dict[str, str],
    delay: float = DEFAULT_DELAY,
    *,
    max_results_per_source: Optional[int] = None,
    per_page: int = DEFAULT_PER_PAGE,
    timeout: float = DEFAULT_TIMEOUT,
) -> List[Dict[str, Any]]:
    """Fetch papers for a list of source IDs."""
    all_records: List[Dict[str, Any]] = []
    for source_id in source_ids:
        raw_records = _fetch_openalex_records(
            source_id=source_id,
            start_year=start_year,
            end_year=end_year,
            headers=headers,
            per_page=per_page,
            timeout=timeout,
            delay=delay,
            max_results=max_results_per_source,
            progress_label=f"Source {source_id}",
        )
        for item in raw_records:
            record = normalise_openalex_record(item)
            record["source_id"] = source_id
            all_records.append(record)
    return all_records


def fetch_papers(
    *,
    source_ids: Dict[str, str],
    venues: Iterable[str],
    start_year: int,
    end_year: int,
    output_dir: Path,
    cache: bool = True,
    headers: Optional[Dict[str, str]] = None,
    delay: float = DEFAULT_DELAY,
    max_results_per_venue: Optional[int] = None,
    per_page: int = DEFAULT_PER_PAGE,
    timeout: float = DEFAULT_TIMEOUT,
) -> List[Dict[str, Any]]:
    """Fetch papers for the requested venues and persist JSONL output."""
    headers = headers or {"User-Agent": build_user_agent()}
    output_dir = output_dir.expanduser().resolve()
    fetched: List[Dict[str, Any]] = []

    for venue in venues:
        source_id = source_ids.get(venue)
        if not source_id:
            continue
        output_path = output_dir / f"papers_{venue}_{start_year}-{end_year}.jsonl"
        if cache and output_path.exists():
            cached_records = _load_jsonl(output_path)
            if max_results_per_venue is not None:
                cached_records = cached_records[:max_results_per_venue]
            fetched.extend(cached_records)
            continue

        raw_records = _fetch_openalex_records(
            source_id=source_id,
            start_year=start_year,
            end_year=end_year,
            headers=headers,
            per_page=per_page,
            timeout=timeout,
            delay=delay,
            max_results=max_results_per_venue,
            progress_label=f"Fetching {venue}",
        )
        records: List[Dict[str, Any]] = []
        for item in raw_records:
            record = normalise_openalex_record(item)
            record["source_id"] = source_id
            record["venue"] = venue
            records.append(record)

        _write_jsonl(records, output_path)
        fetched.extend(records)
    return fetched


__all__ = [
    "build_user_agent",
    "normalise_openalex_record",
    "fetch_papers",
    "fetch_papers_by_source_ids",
]
