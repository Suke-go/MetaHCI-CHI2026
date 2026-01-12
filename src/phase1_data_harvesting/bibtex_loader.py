"""Load BibTeX files (ACM exports) into Phase 1 records."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

try:
    import bibtexparser
    from bibtexparser.bparser import BibTexParser
    from bibtexparser.customization import convert_to_unicode
except ImportError:
    bibtexparser = None  # type: ignore


def _ensure_parser() -> BibTexParser:
    if bibtexparser is None:
        raise ImportError("bibtexparser is required. Install with: pip install bibtexparser")
    parser = BibTexParser(common_strings=True)
    parser.customization = convert_to_unicode
    if hasattr(parser, "ignore_nonstandard_types"):
        parser.ignore_nonstandard_types = True
    return parser


def _parse_year(value: object) -> Optional[int]:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
    return None


def _normalize_author_list(value: str) -> List[str]:
    if not value:
        return []
    parts = [item.strip() for item in value.split(" and ") if item.strip()]
    return parts


def _parse_numpages(value: object) -> Optional[int]:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        match = re.search(r"\d+", value)
        if match:
            return int(match.group(0))
    return None


def _title_matches_patterns(title: str, patterns: List[re.Pattern]) -> bool:
    if not title:
        return False
    return any(pattern.search(title) for pattern in patterns)


def load_bibtex_entries(path: Path) -> List[Dict]:
    """Parse a BibTeX file into entry dicts."""
    parser = _ensure_parser()
    content = path.read_text(encoding="utf-8", errors="replace")
    database = bibtexparser.loads(content, parser=parser)
    return database.entries


def infer_venue_from_path(path: Path, venue_keys: Iterable[str]) -> Optional[str]:
    """Infer venue key from file name."""
    name = path.stem.lower()
    for key in venue_keys:
        if key.lower() in name:
            return key
    return None


def _extract_year_from_path(path: Path) -> Optional[int]:
    for token in path.stem.split("_"):
        if token.isdigit() and len(token) == 4:
            return int(token)
    for part in path.parts:
        if part.isdigit() and len(part) == 4:
            return int(part)
    return None


def entry_to_record(entry: Dict, *, venue: str, source_id: Optional[str]) -> Dict:
    """Normalize a BibTeX entry to the Phase 1 schema."""
    year = _parse_year(entry.get("year"))
    title = (entry.get("title") or "").strip()
    abstract = (entry.get("abstract") or "").strip()
    doi = (entry.get("doi") or "").strip()
    url = (entry.get("url") or "").strip()
    authors = _normalize_author_list(entry.get("author", ""))

    record: Dict = {
        "source": "bibtex",
        "id": doi or entry.get("ID"),
        "doi": doi or None,
        "title": title or None,
        "publication_year": year,
        "publication_date": None,
        "type": "proceedings-article",
        "language": None,
        "abstract_inverted_index": None,
        "abstract": abstract or None,
        "authorships": [
            {"name": author, "orcid": None, "institutions": None} for author in authors
        ]
        if authors
        else None,
        "concepts": None,
        "topics": None,
        "primary_location": {
            "source": entry.get("booktitle"),
            "source_id": source_id,
            "source_type": "conference",
            "landing_page_url": url or None,
            "is_oa": None,
        },
        "host_venue": {
            "display_name": entry.get("booktitle"),
            "publisher": entry.get("publisher"),
            "issn": None,
        },
        "open_access": None,
        "cited_by_count": None,
        "relevance_score": None,
        "referenced_works": [],
        "venue": venue,
        "source_id": source_id,
    }
    return record


def load_bibtex_records(
    bibtex_dir: Path,
    *,
    venue_keys: Iterable[str],
    source_ids: Optional[Dict[str, str]] = None,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    max_records_per_venue: Optional[int] = None,
    require_abstract: bool = False,
    min_numpages: Optional[int] = None,
    exclude_title_patterns: Optional[Iterable[str]] = None,
) -> Dict[str, List[Dict]]:
    """Load BibTeX entries and group by venue."""
    bibtex_dir = bibtex_dir.expanduser().resolve()
    venue_keys = list(venue_keys)
    source_ids = source_ids or {}
    results: Dict[str, List[Dict]] = {key: [] for key in venue_keys}
    counts: Dict[str, int] = {key: 0 for key in venue_keys}
    compiled_patterns = [
        re.compile(pattern, re.IGNORECASE)
        for pattern in (exclude_title_patterns or [])
        if pattern
    ]

    for bib_path in sorted(bibtex_dir.rglob("*.bib")):
        if max_records_per_venue is not None and all(
            count >= max_records_per_venue for count in counts.values()
        ):
            break
        file_year = _extract_year_from_path(bib_path)
        if file_year is not None:
            if start_year and file_year < start_year:
                continue
            if end_year and file_year > end_year:
                continue
        venue = infer_venue_from_path(bib_path, venue_keys)
        if not venue:
            continue
        try:
            entries = load_bibtex_entries(bib_path)
        except Exception:
            continue
        for entry in entries:
            if max_records_per_venue is not None and counts[venue] >= max_records_per_venue:
                break
            year = _parse_year(entry.get("year"))
            if start_year and (year is None or year < start_year):
                continue
            if end_year and (year is None or year > end_year):
                continue
            title = (entry.get("title") or "").strip()
            if compiled_patterns and _title_matches_patterns(title, compiled_patterns):
                continue
            if require_abstract:
                abstract = (entry.get("abstract") or "").strip()
                if not abstract:
                    continue
            if min_numpages is not None:
                numpages = _parse_numpages(entry.get("numpages"))
                if numpages is None or numpages < min_numpages:
                    continue
            record = entry_to_record(entry, venue=venue, source_id=source_ids.get(venue))
            results[venue].append(record)
            counts[venue] += 1

    return results


__all__ = ["load_bibtex_entries", "load_bibtex_records", "entry_to_record"]
