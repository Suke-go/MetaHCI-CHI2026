#!/usr/bin/env python3
"""Phase 1: Advanced Data Harvesting 実行スクリプト

Usage:
    python scripts/run_phase1.py --venue chi --years 2021-2026
    python scripts/phase1.py --all-venues --years 2021-2026
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import json

from phase1_data_harvesting.source_resolver import resolve_source_ids
from phase1_data_harvesting.paper_fetcher import fetch_papers
from phase1_data_harvesting.doi_fetcher import load_doi_list, fetch_papers_by_dois
from phase1_data_harvesting.bibtex_loader import load_bibtex_records
from phase1_data_harvesting.text_reconstructor import reconstruct_texts
from utils.config_loader import load_config


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Data Harvesting")
    parser.add_argument("--venue", help="Specific venue (chi, neurips, etc.)")
    parser.add_argument("--venues", help="Comma-separated venue keys (optional)")
    parser.add_argument("--all-venues", action="store_true", help="Fetch all venues")
    parser.add_argument("--years", default="1999-2025", help="Year range (e.g., 1999-2025)")
    parser.add_argument("--config", type=Path, default="config/venues.yaml", help="Venue config file")
    parser.add_argument("--output", type=Path, default="data/raw", help="Output directory")
    parser.add_argument("--cache", action="store_true", help="Use cache if available")
    parser.add_argument("--max-results-per-venue", type=int, help="Limit results per venue")
    parser.add_argument(
        "--require-abstracts",
        type=int,
        help="Require at least this many reconstructed abstracts per venue",
    )
    parser.add_argument(
        "--min-numpages",
        type=int,
        help="Minimum numpages to keep (BibTeX only)",
    )
    parser.add_argument(
        "--exclude-title-patterns",
        help="Comma-separated regex patterns to exclude titles (BibTeX only)",
    )
    parser.add_argument(
        "--doi-dir",
        type=Path,
        help="Directory containing DOI lists named <venue>.txt",
    )
    parser.add_argument(
        "--doi-only",
        action="store_true",
        help="Only use DOI lists (skip source ID fetch)",
    )
    parser.add_argument(
        "--bibtex-dir",
        type=Path,
        help="Directory containing BibTeX files (filenames should include venue key)",
    )
    parser.add_argument(
        "--bibtex-only",
        action="store_true",
        help="Only use BibTeX files (skip source ID and DOI fetch)",
    )
    parser.add_argument(
        "--source-overrides",
        type=Path,
        help="Optional YAML/JSON map of venue key to OpenAlex Source ID",
    )
    
    args = parser.parse_args()
    
    # Load config
    config_path = args.config
    if not config_path.exists():
        fallback = Path(__file__).resolve().parent.parent / args.config
        if fallback.exists():
            config_path = fallback
    config = load_config(config_path)
    
    # Parse year range
    start_year, end_year = map(int, args.years.split("-"))
    
    print(f"[Phase 1] Starting data harvesting...")
    print(f"  Year range: {start_year}-{end_year}")
    
    # Step 1.1: Resolve Source IDs
    print("\n[Step 1.1] Resolving Source IDs...")
    source_ids = resolve_source_ids(
        config,
        cache=args.cache,
        overrides_path=args.source_overrides,
    )
    print(f"  Resolved {len(source_ids)} source IDs")
    
    # Step 1.2: Fetch papers
    print("\n[Step 1.2] Fetching papers...")
    if args.venues:
        venues = [value.strip() for value in args.venues.split(",") if value.strip()]
    elif args.venue:
        venues = [args.venue]
    elif args.all_venues:
        venues = list(config["venues"].keys())
    else:
        print("[ERROR] Specify --venue, --venues, or --all-venues")
        return 1

    records_by_venue: Dict[str, List[dict]] = {venue: [] for venue in venues}

    if not args.doi_only and not args.bibtex_only:
        papers = fetch_papers(
            source_ids=source_ids,
            venues=venues,
            start_year=start_year,
            end_year=end_year,
            output_dir=args.output,
            cache=args.cache,
            max_results_per_venue=args.max_results_per_venue,
        )
        for paper in papers:
            venue = paper.get("venue")
            if venue in records_by_venue:
                records_by_venue[venue].append(paper)

    if args.doi_dir and not args.bibtex_only:
        doi_dir = args.doi_dir.expanduser().resolve()
        for venue in venues:
            doi_path = doi_dir / f"{venue}.txt"
            dois = load_doi_list(doi_path)
            if args.max_results_per_venue is not None:
                dois = dois[: args.max_results_per_venue]
            if not dois:
                continue
            doi_records = fetch_papers_by_dois(
                dois,
                venue=venue,
                source_id=source_ids.get(venue),
                start_year=start_year,
                end_year=end_year,
            )
            records_by_venue[venue].extend(doi_records)

    if args.bibtex_dir:
        bibtex_dir = args.bibtex_dir
        if not bibtex_dir.exists():
            fallback = Path(__file__).resolve().parent.parent.parent / args.bibtex_dir
            if fallback.exists():
                bibtex_dir = fallback
        title_patterns = None
        if args.exclude_title_patterns:
            title_patterns = [
                pattern.strip()
                for pattern in args.exclude_title_patterns.split(",")
                if pattern.strip()
            ]
        bibtex_records = load_bibtex_records(
            bibtex_dir,
            venue_keys=venues,
            source_ids=source_ids,
            start_year=start_year,
            end_year=end_year,
            max_records_per_venue=args.max_results_per_venue,
            require_abstract=bool(args.require_abstracts),
            min_numpages=args.min_numpages,
            exclude_title_patterns=title_patterns,
        )
        for venue, records in bibtex_records.items():
            records_by_venue[venue].extend(records)

    def dedupe(records: Iterable[dict]) -> List[dict]:
        seen: set[str] = set()
        result: List[dict] = []
        for record in records:
            key = (record.get("id") or record.get("doi") or "").lower()
            if key:
                if key in seen:
                    continue
                seen.add(key)
            result.append(record)
        return result

    output_dir = args.output.expanduser().resolve()
    papers_with_venues: List[dict] = []
    for venue, records in records_by_venue.items():
        merged = dedupe(records)
        if args.max_results_per_venue is not None:
            merged = merged[: args.max_results_per_venue]
        output_path = output_dir / f"papers_{venue}_{start_year}-{end_year}.jsonl"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for record in merged:
                handle.write(json.dumps(record, ensure_ascii=False))
                handle.write("\n")
        papers_with_venues.extend(merged)

    print(f"  Fetched {len(papers_with_venues)} papers")
    
    # Step 1.3: Reconstruct abstracts
    print("\n[Step 1.3] Reconstructing abstracts...")
    papers_with_abstracts = reconstruct_texts(papers_with_venues)
    print(f"  Reconstructed {sum(1 for p in papers_with_abstracts if p.get('abstract'))} abstracts")

    if args.require_abstracts:
        counts = {venue: 0 for venue in venues}
        for paper in papers_with_abstracts:
            venue = paper.get("venue")
            if venue in counts and paper.get("abstract"):
                counts[venue] += 1
        missing = {venue: count for venue, count in counts.items() if count < args.require_abstracts}
        if missing:
            print(f"[ERROR] Abstract requirement not met: {missing}")
            return 1

    print("\n[Phase 1] Complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())






