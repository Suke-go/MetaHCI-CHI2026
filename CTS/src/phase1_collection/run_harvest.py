"""Run OpenAlex data harvesting for HCI venues.

This script fetches paper metadata from all configured HCI venues
and saves them as JSONL files organized by venue and year.

Usage:
    python -m src.phase1_collection.run_harvest
    
    # Or with custom config
    python -m src.phase1_collection.run_harvest --config config/venues.yaml
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

from .openalex_client import OpenAlexHarvester


def load_config(config_path: Path) -> dict:
    """Load venue configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_harvest(config_path: Path, output_dir: Path, priority_filter: int = 2):
    """Run the full harvesting pipeline.
    
    Args:
        config_path: Path to venues.yaml configuration
        output_dir: Directory to save harvested data
        priority_filter: Only harvest venues with priority <= this value
    """
    config = load_config(config_path)
    
    # Extract settings
    venues = config.get("venues", {})
    collection_config = config.get("collection", {})
    api_config = collection_config.get("api", {})
    
    start_year = collection_config.get("start_year", 1990)
    end_year = collection_config.get("end_year", 2024)
    
    # Initialize harvester
    harvester = OpenAlexHarvester(
        email=api_config.get("email", "research@example.com"),
        per_page=api_config.get("per_page", 200),
        max_retries=api_config.get("max_retries", 3),
    )
    
    # Filter venues by priority
    active_venues = {
        key: venue 
        for key, venue in venues.items() 
        if venue.get("priority", 99) <= priority_filter
    }
    
    print(f"Harvesting {len(active_venues)} venues from {start_year} to {end_year}")
    print(f"Active venues: {list(active_venues.keys())}")
    
    # Harvest each venue
    all_papers = []
    venue_counts = {}
    
    for venue_key, venue_info in active_venues.items():
        venue_id = venue_info["openalex_id"]
        venue_name = venue_info["name"]
        
        print(f"\n{'='*60}")
        print(f"Harvesting: {venue_name}")
        print(f"OpenAlex ID: {venue_id}")
        print(f"{'='*60}")
        
        papers = harvester.fetch_venue_papers(
            venue_id=venue_id,
            start_year=start_year,
            end_year=end_year,
        )
        
        # Add venue metadata
        for paper in papers:
            paper["_venue_key"] = venue_key
            paper["_venue_name"] = venue_name
            
        all_papers.extend(papers)
        venue_counts[venue_key] = len(papers)
        
        # Save per-venue file
        venue_output = output_dir / "by_venue" / f"{venue_key}.jsonl"
        harvester.save_papers_jsonl(papers, venue_output)
    
    # Save combined file
    combined_output = output_dir / "all_papers.jsonl"
    harvester.save_papers_jsonl(all_papers, combined_output)
    
    # Organize by year
    papers_by_year = defaultdict(list)
    for paper in all_papers:
        year = paper.get("publication_year")
        if year:
            papers_by_year[year].append(paper)
    
    # Save per-year files
    for year, year_papers in sorted(papers_by_year.items()):
        year_output = output_dir / "by_year" / f"{year}.jsonl"
        harvester.save_papers_jsonl(year_papers, year_output, reconstruct_abstracts=True)
    
    # Save statistics
    stats = {
        "total_papers": len(all_papers),
        "venues": venue_counts,
        "years": {year: len(papers) for year, papers in sorted(papers_by_year.items())},
        "config": {
            "start_year": start_year,
            "end_year": end_year,
            "active_venues": list(active_venues.keys()),
        }
    }
    
    stats_path = output_dir / "harvest_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print(f"\n{'='*60}")
    print("HARVEST COMPLETE")
    print(f"{'='*60}")
    print(f"Total papers: {len(all_papers)}")
    print(f"\nPapers by venue:")
    for venue, count in sorted(venue_counts.items(), key=lambda x: -x[1]):
        print(f"  {venue}: {count}")
    print(f"\nPapers by year (sample):")
    years = sorted(papers_by_year.keys())
    for year in years[:5] + ["..."] + years[-5:]:
        if year == "...":
            print(f"  ...")
        else:
            print(f"  {year}: {len(papers_by_year[year])}")
    print(f"\nOutput: {output_dir}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(description="Harvest HCI papers from OpenAlex")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/venues.yaml"),
        help="Path to venue configuration file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw"),
        help="Output directory for harvested data",
    )
    parser.add_argument(
        "--priority",
        type=int,
        default=2,
        help="Maximum venue priority to include (1=primary, 2=secondary)",
    )
    
    args = parser.parse_args()
    
    run_harvest(args.config, args.output, args.priority)


if __name__ == "__main__":
    main()
