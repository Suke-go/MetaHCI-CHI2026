#!/usr/bin/env python3
"""Phase 3: Void Detection execution script."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from phase3_void_detection.boundary_analysis import approximate_void_boundaries
from phase3_void_detection.persistence_filter import filter_voids
from phase3_void_detection.persistent_homology import (
    compute_persistence,
    recommend_max_epsilon,
    recommend_max_epsilon_for_avg_degree,
)
from utils.config_loader import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3: Void Detection")
    parser.add_argument("--params", type=Path, default="config/tda_params.yaml", help="TDA params YAML")
    parser.add_argument("--data-dir", type=Path, default="data", help="Base data directory")
    parser.add_argument("--results-dir", type=Path, default="results", help="Results output directory")
    parser.add_argument("--max-epsilon", type=float, help="Override max epsilon")
    parser.add_argument("--max-epsilon-quantile", type=float, help="Override epsilon quantile")
    parser.add_argument(
        "--target-avg-degree",
        type=float,
        help="Target average degree to derive epsilon (overrides quantile)",
    )
    return parser.parse_args()


def _save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _maybe_plot_diagram(intervals: list[tuple[float, float]], dim: int, path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        from gudhi import plot_persistence_diagram
    except Exception:
        return
    tagged = [(dim, (birth, death)) for birth, death in intervals]
    plot_persistence_diagram(tagged)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def main() -> int:
    args = parse_args()
    params = load_config(args.params)

    sc_params = params.get("simplicial_complex", {})
    filtration_params = sc_params.get("filtration", {})
    void_params = params.get("void_detection", {})
    homology_params = void_params.get("homology", {})
    filtering_params = void_params.get("filtering", {})
    boundary_params = void_params.get("boundary_analysis", {})

    data_dir = args.data_dir.expanduser().resolve()
    distance_path = data_dir / "processed" / "networks" / "distance_matrix.npy"
    if not distance_path.exists():
        print(f"[ERROR] Distance matrix not found: {distance_path}")
        return 1

    distance_matrix = np.load(distance_path)
    max_epsilon = args.max_epsilon if args.max_epsilon is not None else filtration_params.get("max_epsilon")
    target_avg_degree = args.target_avg_degree
    if target_avg_degree is None:
        target_avg_degree = filtration_params.get("target_avg_degree")
    if max_epsilon is None:
        if target_avg_degree is not None:
            max_epsilon = recommend_max_epsilon_for_avg_degree(
                distance_matrix,
                target_avg_degree=float(target_avg_degree),
            )
        else:
            quantile = (
                args.max_epsilon_quantile
                if args.max_epsilon_quantile is not None
                else filtration_params.get("max_epsilon_quantile", 0.95)
            )
            max_epsilon = recommend_max_epsilon(distance_matrix, quantile=float(quantile))

    result = compute_persistence(
        distance_matrix,
        max_dimension=int(sc_params.get("max_dimension", 3)),
        max_edge_length=float(max_epsilon),
    )

    intervals_by_dim = result["intervals_by_dim"]
    results_dir = args.results_dir.expanduser().resolve()

    for dim, intervals in intervals_by_dim.items():
        _save_json(results_dir / "persistence_diagrams" / f"h{dim}_pd.json", intervals)
        _maybe_plot_diagram(intervals, dim, results_dir / "persistence_diagrams" / f"h{dim}_pd.png")

    h2_intervals = intervals_by_dim.get(2, [])
    voids = filter_voids(
        h2_intervals,
        min_persistence=float(homology_params.get("min_persistence", 0.0)),
        top_k=int(filtering_params.get("top_k", 20)),
        percentile=float(filtering_params.get("persistence_percentile", 0.0))
        if filtering_params.get("persistence_percentile") is not None
        else None,
    )

    paper_index_path = data_dir / "metadata" / "paper_index.json"
    if paper_index_path.exists():
        paper_index = json.loads(paper_index_path.read_text(encoding="utf-8"))
    else:
        paper_index = []

    boundaries = approximate_void_boundaries(
        distance_matrix,
        voids,
        paper_index,
        min_boundary_size=int(boundary_params.get("min_boundary_size", 3)),
        max_boundary_size=int(boundary_params.get("max_boundary_size", 50)),
    )

    _save_json(results_dir / "voids" / "top_k_voids.json", {"voids": voids})
    _save_json(results_dir / "voids" / "void_boundaries.json", {"boundaries": boundaries})

    print(f"[Phase 3] Complete. Voids: {len(voids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
