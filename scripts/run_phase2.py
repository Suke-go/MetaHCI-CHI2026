#!/usr/bin/env python3
"""Phase 2: Network Modeling execution script."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# Add src and project root to path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.append(str(ROOT_DIR))

from phase2_network_modeling.citation_network import build_citation_edges, save_citation_edges
from phase2_network_modeling.data_loader import load_papers_from_dir
from phase2_network_modeling.embeddings import (
    build_paper_index,
    compute_and_save_embeddings,
    save_paper_index,
)
from phase2_network_modeling.similarity import compute_and_save_distance
from utils.config_loader import load_config
from utils.env import load_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2: Network Modeling")
    parser.add_argument("--raw-dir", type=Path, default="data/raw", help="Raw papers directory")
    parser.add_argument("--params", type=Path, default="config/tda_params.yaml", help="TDA params YAML")
    parser.add_argument("--venues", help="Comma-separated venue keys (optional)")
    parser.add_argument("--max-papers", type=int, help="Override sampling max papers")
    parser.add_argument("--year-start", type=int, help="Override start year filter")
    parser.add_argument("--year-end", type=int, help="Override end year filter")
    parser.add_argument(
        "--sampling-strategy",
        choices=("random", "stratified_venue"),
        help="Override sampling strategy",
    )
    parser.add_argument("--seed", type=int, help="Override sampling seed")
    parser.add_argument("--source-type", help="Filter by primary_location.source_type")
    parser.add_argument("--work-types", help="Comma-separated work types filter")
    parser.add_argument("--output-dir", type=Path, default="data", help="Base output directory")
    return parser.parse_args()


def main() -> int:
    load_env()
    args = parse_args()
    params = load_config(args.params)

    network_params = params.get("network_modeling", {})
    data_params = network_params.get("data", {})
    sampling_params = network_params.get("sampling", {})
    embedding_params = network_params.get("embedding", {})
    similarity_params = network_params.get("similarity", {})
    citation_params = network_params.get("citation", {})

    venues = [v.strip() for v in args.venues.split(",")] if args.venues else None

    max_papers = args.max_papers if args.max_papers is not None else sampling_params.get("max_papers")
    year_start = args.year_start if args.year_start is not None else data_params.get("year_start")
    year_end = args.year_end if args.year_end is not None else data_params.get("year_end")
    strategy = args.sampling_strategy or sampling_params.get("strategy", "random")
    seed = args.seed if args.seed is not None else sampling_params.get("seed", 42)
    source_type = args.source_type if args.source_type else data_params.get("source_type")

    work_types = args.work_types if args.work_types else data_params.get("work_types")
    if isinstance(work_types, str):
        work_types = [item.strip() for item in work_types.split(",") if item.strip()]

    papers = load_papers_from_dir(
        args.raw_dir,
        venues=venues,
        start_year=year_start,
        end_year=year_end,
        source_type=source_type,
        work_types=work_types,
        max_papers=max_papers,
        strategy=strategy,
        seed=seed,
        dedupe=sampling_params.get("dedupe", True),
    )

    if not papers:
        print("[ERROR] No papers loaded for Phase 2.")
        return 1

    output_dir = args.output_dir.expanduser().resolve()
    index = build_paper_index(papers)
    save_paper_index(index, output_dir / "metadata" / "paper_index.json")

    embeddings = compute_and_save_embeddings(
        papers,
        output_path=output_dir / "processed" / "embeddings" / "paper_embeddings.npy",
        model_name=embedding_params.get("model_name", "models/embedding-001"),
        task_type=embedding_params.get("task_type", "retrieval_document"),
        batch_size=embedding_params.get("batch_size", 32),
        max_retries=embedding_params.get("max_retries", 5),
        initial_delay=embedding_params.get("initial_delay", 1.0),
    )

    compute_and_save_distance(
        embeddings,
        distance_path=output_dir / "processed" / "networks" / "distance_matrix.npy",
        similarity_path=output_dir / "processed" / "networks" / "similarity_matrix.npy",
        metric=similarity_params.get("metric", "cosine"),
    )

    if citation_params.get("enable", False):
        venues_config = load_config(Path("config") / "venues.yaml")
        venue_strata = {
            key: value.get("stratum")
            for key, value in (venues_config.get("venues") or {}).items()
        }
        edges = build_citation_edges(
            papers,
            venue_strata=venue_strata,
            cross_weight=citation_params.get("cross_field_weight", 2.0),
            within_weight=citation_params.get("within_field_weight", 1.0),
        )
        save_citation_edges(edges, output_dir / "processed" / "networks" / "citation_edges.jsonl")

    print(f"[Phase 2] Complete. Papers: {len(papers)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
