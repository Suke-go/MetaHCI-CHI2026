"""Phase 1: Advanced data harvesting utilities."""

from .source_resolver import resolve_source_id, resolve_source_ids, resolve_all_source_ids
from .paper_fetcher import (
    build_user_agent,
    normalise_openalex_record,
    fetch_papers,
    fetch_papers_by_source_ids,
)
from .doi_fetcher import load_doi_list, fetch_papers_by_dois
from .bibtex_loader import load_bibtex_records, entry_to_record
from .text_reconstructor import rebuild_openalex_abstract, reconstruct_texts
from .data_validator import validate_papers, validate_output_dir

__all__ = [
    "resolve_source_id",
    "resolve_source_ids",
    "resolve_all_source_ids",
    "fetch_papers",
    "fetch_papers_by_source_ids",
    "build_user_agent",
    "normalise_openalex_record",
    "load_doi_list",
    "fetch_papers_by_dois",
    "load_bibtex_records",
    "entry_to_record",
    "rebuild_openalex_abstract",
    "reconstruct_texts",
    "validate_papers",
    "validate_output_dir",
]
