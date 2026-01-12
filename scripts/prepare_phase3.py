#!/usr/bin/env python3
"""Prepare Phase 3 inputs by splitting distance matrices."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

# Add src to path
ROOT_DIR = Path(__file__).parent.parent
import sys

sys.path.insert(0, str(ROOT_DIR / "src"))

from phase3_void_detection.persistent_homology import (
    recommend_max_epsilon,
    recommend_max_epsilon_for_avg_degree,
)
from utils.config_loader import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Phase 3 split inputs")
    parser.add_argument("--data-dir", type=Path, required=True, help="Phase 2 output directory")
    parser.add_argument("--output-dir", type=Path, help="Directory to write split inputs")
    parser.add_argument(
        "--split-by",
        choices=("none", "venue", "year", "venue-year"),
        default="none",
        help="Split strategy",
    )
    parser.add_argument("--min-size", type=int, default=200, help="Minimum group size")
    parser.add_argument("--max-size", type=int, help="Maximum group size (sample if exceeded)")
    parser.add_argument(
        "--target-avg-degree",
        type=float,
        help="Target average degree to derive epsilon (overrides quantile)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed")
    parser.add_argument(
        "--params",
        type=Path,
        default="config/tda_params.yaml",
        help="TDA params YAML",
    )
    return parser.parse_args()


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip())
    return cleaned.strip("_").lower() or "unknown"


def _group_key(paper: Dict, mode: str) -> str:
    venue = paper.get("venue") or "unknown"
    year = paper.get("publication_year") or "unknown"
    if mode == "venue":
        return str(venue)
    if mode == "year":
        return str(year)
    if mode == "venue-year":
        return f"{venue}_{year}"
    return "all"


def _load_inputs(data_dir: Path) -> tuple[np.ndarray, List[Dict]]:
    distance_path = data_dir / "processed" / "networks" / "distance_matrix.npy"
    index_path = data_dir / "metadata" / "paper_index.json"
    if not distance_path.exists():
        raise FileNotFoundError(f"Distance matrix not found: {distance_path}")
    if not index_path.exists():
        raise FileNotFoundError(f"Paper index not found: {index_path}")
    distance = np.load(distance_path)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    return distance, index


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = (args.output_dir or (data_dir / "phase3_inputs")).expanduser().resolve()

    params_path = args.params
    if not params_path.exists():
        fallback = ROOT_DIR / args.params
        if fallback.exists():
            params_path = fallback
    params = load_config(params_path)
    quantile = (
        params.get("simplicial_complex", {})
        .get("filtration", {})
        .get("max_epsilon_quantile", 0.95)
    )
    target_avg_degree = args.target_avg_degree
    if target_avg_degree is None:
        target_avg_degree = (
            params.get("simplicial_complex", {})
            .get("filtration", {})
            .get("target_avg_degree")
        )

    distance, index = _load_inputs(data_dir)

    groups: Dict[str, List[int]] = {}
    for idx, paper in enumerate(index):
        key = _group_key(paper, args.split_by)
        groups.setdefault(key, []).append(idx)

    plan = {
        "split_by": args.split_by,
        "min_size": args.min_size,
        "max_size": args.max_size,
        "groups": [],
    }

    rng = random.Random(args.seed)

    for key, indices in sorted(groups.items()):
        size = len(indices)
        if size < args.min_size:
            plan["groups"].append(
                {
                    "name": key,
                    "size": size,
                    "status": "skipped",
                    "reason": "below_min_size",
                }
            )
            continue
        if args.max_size and size > args.max_size:
            indices = rng.sample(indices, args.max_size)
            size = len(indices)

        indices = sorted(indices)
        sub_distance = distance[np.ix_(indices, indices)]
        sub_index = [index[i] for i in indices]

        group_dir = output_dir / _slugify(key)
        (group_dir / "processed" / "networks").mkdir(parents=True, exist_ok=True)
        (group_dir / "metadata").mkdir(parents=True, exist_ok=True)
        np.save(group_dir / "processed" / "networks" / "distance_matrix.npy", sub_distance)
        (group_dir / "metadata" / "paper_index.json").write_text(
            json.dumps(sub_index, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if target_avg_degree is not None:
            recommended = recommend_max_epsilon_for_avg_degree(
                sub_distance,
                target_avg_degree=float(target_avg_degree),
            )
        else:
            recommended = recommend_max_epsilon(sub_distance, quantile=float(quantile))
        plan["groups"].append(
            {
                "name": key,
                "size": size,
                "status": "ready",
                "data_dir": str(group_dir),
                "recommended_max_epsilon": recommended,
                "run_command": (
                    f"python scripts/run_phase3.py --data-dir {group_dir} "
                    f"--max-epsilon {recommended:.6f} "
                    f"--results-dir results/experiments/{_slugify(key)}"
                ),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "phase3_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[Phase 3 Prep] Wrote plan to {output_dir / 'phase3_plan.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
