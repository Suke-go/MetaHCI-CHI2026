"""OpenAlex API client for HCI literature harvesting.

This module provides a robust client for fetching paper metadata from OpenAlex API
with cursor-based pagination, rate limiting, and abstract reconstruction.

Usage:
    from src.phase1_collection.openalex_client import OpenAlexHarvester
    
    harvester = OpenAlexHarvester(email="your@email.com")
    papers = harvester.fetch_venue_papers(
        venue_id="S4210172589",  # CHI
        start_year=1990,
        end_year=2024
    )
"""

import json
import time
from pathlib import Path
from typing import Iterator, Optional

import pyalex
from pyalex import Works
from tqdm import tqdm


class OpenAlexHarvester:
    """Client for harvesting HCI papers from OpenAlex API."""
    
    def __init__(
        self,
        email: str = "research@example.com",
        per_page: int = 200,
        max_retries: int = 3,
        retry_delay: float = 5.0,
    ):
        """Initialize the harvester.
        
        Args:
            email: Email for OpenAlex polite pool (faster rate limits)
            per_page: Number of results per page (max 200)
            max_retries: Number of retries on API failure
            retry_delay: Delay between retries in seconds
        """
        self.email = email
        self.per_page = min(per_page, 200)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        # Configure pyalex
        pyalex.config.email = email
        
    def fetch_venue_papers(
        self,
        venue_id: str,
        start_year: int = 1990,
        end_year: int = 2024,
        select_fields: Optional[list[str]] = None,
    ) -> list[dict]:
        """Fetch all papers from a venue within a year range.
        
        Args:
            venue_id: OpenAlex source ID (e.g., "S4210172589" for CHI)
            start_year: Start year (inclusive)
            end_year: End year (inclusive)
            select_fields: Fields to retrieve (None for all)
            
        Returns:
            List of paper dictionaries
        """
        if select_fields is None:
            select_fields = [
                "id", "doi", "title", "publication_year",
                "abstract_inverted_index", "concepts", "authorships",
                "cited_by_count", "referenced_works", "primary_location"
            ]
        
        # Build filter
        # Note: OpenAlex uses full URL for source ID in filters
        full_venue_id = f"https://openalex.org/{venue_id}"
        
        filters = {
            "publication_year": f"{start_year}-{end_year}",
            "primary_location.source.id": full_venue_id,
        }
        
        # Build query
        query = Works().filter(**filters).select(select_fields)
        
        # Fetch with cursor pagination
        results = []
        retries = 0
        
        try:
            for page in tqdm(
                query.paginate(per_page=self.per_page, cursor="*"),
                desc=f"Fetching {venue_id}",
            ):
                results.extend(page)
        except Exception as e:
            if retries < self.max_retries:
                retries += 1
                print(f"API error, retrying ({retries}/{self.max_retries}): {e}")
                time.sleep(self.retry_delay)
            else:
                raise
                
        return results
    
    def fetch_multiple_venues(
        self,
        venue_ids: list[str],
        start_year: int = 1990,
        end_year: int = 2024,
    ) -> dict[str, list[dict]]:
        """Fetch papers from multiple venues.
        
        Args:
            venue_ids: List of OpenAlex source IDs
            start_year: Start year (inclusive)
            end_year: End year (inclusive)
            
        Returns:
            Dictionary mapping venue_id to list of papers
        """
        all_papers = {}
        
        for venue_id in venue_ids:
            print(f"\nHarvesting {venue_id}...")
            papers = self.fetch_venue_papers(venue_id, start_year, end_year)
            all_papers[venue_id] = papers
            print(f"  Retrieved {len(papers)} papers")
            
            # Be polite to API
            time.sleep(1.0)
            
        return all_papers
    
    @staticmethod
    def reconstruct_abstract(inverted_index: Optional[dict]) -> str:
        """Reconstruct abstract text from OpenAlex inverted index format.
        
        OpenAlex stores abstracts as inverted indices to save storage.
        Format: {"word": [position1, position2, ...], ...}
        
        Args:
            inverted_index: Abstract in inverted index format
            
        Returns:
            Reconstructed abstract text
        """
        if not inverted_index:
            return ""
            
        # Find the maximum position to determine text length
        max_pos = 0
        for positions in inverted_index.values():
            if positions:
                max_pos = max(max_pos, max(positions))
                
        # Create position-to-word mapping
        text_array = [""] * (max_pos + 1)
        
        for word, positions in inverted_index.items():
            for pos in positions:
                text_array[pos] = word
                
        # Join with spaces
        return " ".join(text_array)
    
    def save_papers_jsonl(
        self,
        papers: list[dict],
        output_path: Path,
        reconstruct_abstracts: bool = True,
    ) -> None:
        """Save papers to JSONL format.
        
        Args:
            papers: List of paper dictionaries
            output_path: Path to output file
            reconstruct_abstracts: Whether to reconstruct abstract text
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            for paper in papers:
                # Optionally reconstruct abstract
                if reconstruct_abstracts and paper.get("abstract_inverted_index"):
                    paper["abstract"] = self.reconstruct_abstract(
                        paper["abstract_inverted_index"]
                    )
                    
                f.write(json.dumps(paper, ensure_ascii=False) + "\n")
                
        print(f"Saved {len(papers)} papers to {output_path}")


def load_papers_jsonl(path: Path) -> Iterator[dict]:
    """Load papers from JSONL file.
    
    Args:
        path: Path to JSONL file
        
    Yields:
        Paper dictionaries
    """
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)
