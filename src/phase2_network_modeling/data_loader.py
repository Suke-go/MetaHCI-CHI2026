"""Load and sample paper records for Phase 2 processing."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional


def _dedupe_key(paper: Dict) -> Optional[str]:
    value = paper.get("id") or paper.get("doi")
    if not value:
        return None
    return str(value).lower()


def iter_papers_from_dir(
    raw_dir: Path,
    *,
    venues: Optional[Iterable[str]] = None,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    source_type: Optional[str] = None,
    work_types: Optional[Iterable[str]] = None,
) -> Iterator[Dict]:
    """Stream paper records from JSONL files with optional filtering."""
    raw_dir = raw_dir.expanduser().resolve()
    venue_set = set(venues) if venues else None
    type_set = set(work_types) if work_types else None

    for file_path in sorted(raw_dir.glob("papers_*.jsonl")):
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                paper = json.loads(line)
                venue = paper.get("venue")
                if venue_set and venue not in venue_set:
                    continue
                year = paper.get("publication_year")
                if start_year and (not year or year < start_year):
                    continue
                if end_year and (not year or year > end_year):
                    continue
                if source_type:
                    primary_location = paper.get("primary_location") or {}
                    if primary_location.get("source_type") != source_type:
                        continue
                if type_set:
                    if paper.get("type") not in type_set:
                        continue
                yield paper


def sample_papers(
    papers: Iterable[Dict],
    *,
    max_papers: Optional[int] = None,
    strategy: str = "random",
    seed: int = 42,
    dedupe: bool = True,
) -> List[Dict]:
    """Sample papers from an iterable using reservoir sampling."""
    if not max_papers:
        return list(papers)

    if strategy == "stratified_venue":
        rng = random.Random(seed)
        items: List[Dict] = []
        seen: set[str] = set()
        for paper in papers:
            if dedupe:
                key = _dedupe_key(paper)
                if key and key in seen:
                    continue
                if key:
                    seen.add(key)
            items.append(paper)

        groups: Dict[str, List[Dict]] = {}
        for paper in items:
            venue = paper.get("venue") or "unknown"
            groups.setdefault(venue, []).append(paper)

        venues = sorted(groups.keys())
        if not venues:
            return []
        per_group = max_papers // len(venues)
        remainder = max_papers % len(venues)

        sample: List[Dict] = []
        for venue in venues:
            group = groups[venue]
            rng.shuffle(group)
            take = min(per_group, len(group))
            sample.extend(group[:take])
            groups[venue] = group[take:]

        if remainder:
            pool = [paper for group in groups.values() for paper in group]
            rng.shuffle(pool)
            sample.extend(pool[:remainder])
        return sample

    if strategy != "random":
        raise ValueError(f"Unsupported sampling strategy: {strategy}")

    rng = random.Random(seed)
    sample: List[Dict] = []
    seen: set[str] = set()
    count = 0

    for paper in papers:
        if dedupe:
            key = _dedupe_key(paper)
            if key and key in seen:
                continue
            if key:
                seen.add(key)

        count += 1
        if len(sample) < max_papers:
            sample.append(paper)
        else:
            idx = rng.randint(0, count - 1)
            if idx < max_papers:
                sample[idx] = paper

    return sample


def load_papers_from_dir(
    raw_dir: Path,
    *,
    venues: Optional[Iterable[str]] = None,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    source_type: Optional[str] = None,
    work_types: Optional[Iterable[str]] = None,
    max_papers: Optional[int] = None,
    strategy: str = "random",
    seed: int = 42,
    dedupe: bool = True,
) -> List[Dict]:
    """Load papers from disk and apply sampling."""
    stream = iter_papers_from_dir(
        raw_dir,
        venues=venues,
        start_year=start_year,
        end_year=end_year,
        source_type=source_type,
        work_types=work_types,
    )
    return sample_papers(
        stream,
        max_papers=max_papers,
        strategy=strategy,
        seed=seed,
        dedupe=dedupe,
    )


__all__ = ["iter_papers_from_dir", "load_papers_from_dir", "sample_papers"]
