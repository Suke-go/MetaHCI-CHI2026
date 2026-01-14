#!/usr/bin/env python3
"""結果検証スクリプト

各フェーズの結果を検証し、検証レポートを生成します。
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any

import numpy as np


def validate_phase1(data_dir: Path) -> Dict[str, Any]:
    """Phase 1結果の検証"""
    results = {
        "phase": "Phase 1: Data Harvesting",
        "status": "unknown",
        "checks": []
    }
    
    # 論文データファイルの存在確認
    paper_files = list(data_dir.glob("papers_*.jsonl"))
    if not paper_files:
        results["status"] = "failed"
        results["checks"].append({
            "check": "Paper files exist",
            "status": "failed",
            "message": "No paper files found"
        })
        return results
    
    # 各ファイルの検証
    total_papers = 0
    papers_with_abstracts = 0
    
    for paper_file in paper_files:
        with open(paper_file) as f:
            for line in f:
                if line.strip():
                    paper = json.loads(line)
                    total_papers += 1
                    if paper.get("abstract"):
                        papers_with_abstracts += 1
    
    results["checks"].append({
        "check": "Paper files exist",
        "status": "passed",
        "details": {"num_files": len(paper_files), "total_papers": total_papers}
    })
    
    abstract_rate = papers_with_abstracts / total_papers if total_papers > 0 else 0
    results["checks"].append({
        "check": "Abstract reconstruction rate",
        "status": "passed" if abstract_rate > 0.8 else "warning",
        "details": {
            "rate": f"{abstract_rate:.2%}",
            "papers_with_abstracts": papers_with_abstracts,
            "total_papers": total_papers
        }
    })
    
    results["status"] = "passed"
    return results


def validate_phase2(processed_dir: Path) -> Dict[str, Any]:
    """Phase 2結果の検証"""
    results = {
        "phase": "Phase 2: Network Modeling",
        "status": "unknown",
        "checks": []
    }
    
    # 距離行列の検証
    distance_matrix_file = processed_dir / "networks" / "distance_matrix.npy"
    if not distance_matrix_file.exists():
        results["status"] = "failed"
        results["checks"].append({
            "check": "Distance matrix exists",
            "status": "failed",
            "message": "Distance matrix file not found"
        })
        return results
    
    distance_matrix = np.load(distance_matrix_file)
    
    # 対称性チェック
    is_symmetric = np.allclose(distance_matrix, distance_matrix.T)
    results["checks"].append({
        "check": "Distance matrix symmetry",
        "status": "passed" if is_symmetric else "failed",
        "details": {"shape": distance_matrix.shape}
    })
    
    # 非負性チェック
    is_nonnegative = np.all(distance_matrix >= 0)
    results["checks"].append({
        "check": "Distance matrix non-negativity",
        "status": "passed" if is_nonnegative else "failed"
    })
    
    # 対角要素が0
    diagonal_zero = np.all(np.diag(distance_matrix) == 0)
    results["checks"].append({
        "check": "Distance matrix diagonal is zero",
        "status": "passed" if diagonal_zero else "failed"
    })
    
    results["status"] = "passed" if all(c["status"] == "passed" for c in results["checks"]) else "failed"
    return results


def validate_phase3(results_dir: Path) -> Dict[str, Any]:
    """Phase 3結果の検証"""
    results = {
        "phase": "Phase 3: Void Detection",
        "status": "unknown",
        "checks": []
    }
    
    # Persistence Diagramの存在確認
    pd_files = list(results_dir.glob("persistence_diagrams/*_pd.png"))
    if not pd_files:
        pd_files = list(results_dir.glob("persistence_diagrams/*_pd.json"))
    results["checks"].append({
        "check": "Persistence diagrams exist",
        "status": "passed" if pd_files else "failed",
        "details": {"num_files": len(pd_files)}
    })
    
    # Void結果の存在確認
    voids_file = results_dir / "voids" / "top_k_voids.json"
    if voids_file.exists():
        with open(voids_file) as f:
            voids_data = json.load(f)
        num_voids = len(voids_data.get("voids", []))
        results["checks"].append({
            "check": "Top-K voids extracted",
            "status": "passed",
            "details": {"num_voids": num_voids}
        })
    else:
        results["checks"].append({
            "check": "Top-K voids extracted",
            "status": "failed",
            "message": "Voids file not found"
        })
    
    results["status"] = "passed" if all(c["status"] == "passed" for c in results["checks"]) else "failed"
    return results


def main():
    parser = argparse.ArgumentParser(description="Validate TDA pipeline results")
    parser.add_argument("--phase", choices=["1", "2", "3", "all"], default="all", help="Phase to validate")
    parser.add_argument("--data-dir", type=Path, default="data", help="Data directory")
    parser.add_argument("--results-dir", type=Path, default="results", help="Results directory")
    parser.add_argument("--output", type=Path, help="Output validation report path")
    
    args = parser.parse_args()
    
    validation_results = []
    
    if args.phase in ["1", "all"]:
        print("Validating Phase 1...")
        results = validate_phase1(args.data_dir / "raw")
        validation_results.append(results)
        print(f"  Status: {results['status']}")
    
    if args.phase in ["2", "all"]:
        print("Validating Phase 2...")
        results = validate_phase2(args.data_dir / "processed")
        validation_results.append(results)
        print(f"  Status: {results['status']}")
    
    if args.phase in ["3", "all"]:
        print("Validating Phase 3...")
        results = validate_phase3(args.results_dir)
        validation_results.append(results)
        print(f"  Status: {results['status']}")
    
    # Generate report
    report = {
        "validation_summary": {
            "total_phases": len(validation_results),
            "passed": sum(1 for r in validation_results if r["status"] == "passed"),
            "failed": sum(1 for r in validation_results if r["status"] == "failed"),
        },
        "phase_results": validation_results
    }
    
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nValidation report saved to {args.output}")
    else:
        print("\nValidation Report:")
        print(json.dumps(report, indent=2))
    
    # Exit code
    if all(r["status"] == "passed" for r in validation_results):
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())






