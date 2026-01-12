"""Run bootstrap stability analysis for all years (1991-2024).

Estimated time: ~15 min/year × 34 years = ~8.5 hours total

Usage:
    python run_full_bootstrap.py                    # All years (1991-2024)
    python run_full_bootstrap.py --start 2020       # From 2020 onwards
    python run_full_bootstrap.py --years 2020 2021  # Specific years
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run bootstrap for all years")
    parser.add_argument("--start", type=int, default=1991, help="Start year")
    parser.add_argument("--end", type=int, default=2024, help="End year")
    parser.add_argument("--years", type=int, nargs="*", help="Specific years to run")
    parser.add_argument("--n-bootstrap", type=int, default=100, help="Bootstrap iterations")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    
    args = parser.parse_args()
    
    # Determine years to process
    if args.years:
        years = args.years
    else:
        years = list(range(args.start, args.end + 1))
    
    # Check which years already have results
    results_dir = Path("results/bootstrap")
    existing = set()
    if results_dir.exists():
        for f in results_dir.glob("bootstrap_stability_*.json"):
            try:
                year = int(f.stem.split("_")[-1])
                existing.add(year)
            except ValueError:
                pass
    
    pending = [y for y in years if y not in existing]
    
    print("=" * 60)
    print(f"FULL BOOTSTRAP STABILITY ANALYSIS")
    print("=" * 60)
    print(f"Total years requested: {len(years)}")
    print(f"Already completed: {len(existing)}")
    print(f"Pending: {len(pending)}")
    print(f"n_bootstrap: {args.n_bootstrap}")
    print(f"Estimated time: ~{len(pending) * 15} minutes")
    print()
    
    if not pending:
        print("All years already completed!")
        return
    
    print(f"Years to process: {pending}")
    print()
    
    if args.dry_run:
        print("[DRY RUN] Would run the following commands:")
        for year in pending:
            print(f"  python -m src.phase3_topology.bootstrap_stability --year {year} --n-bootstrap {args.n_bootstrap}")
        return
    
    # Run each year
    total_start = time.time()
    
    for idx, year in enumerate(pending):
        print()
        print(f"[{idx+1}/{len(pending)}] Processing year {year}...")
        print("-" * 40)
        
        cmd = [
            sys.executable, "-m", "src.phase3_topology.bootstrap_stability",
            "--year", str(year),
            "--n-bootstrap", str(args.n_bootstrap),
        ]
        
        year_start = time.time()
        result = subprocess.run(cmd, cwd=Path(__file__).parent)
        year_elapsed = time.time() - year_start
        
        if result.returncode != 0:
            print(f"ERROR: Year {year} failed with code {result.returncode}")
            continue
        
        print(f"Year {year} completed in {year_elapsed/60:.1f} minutes")
        
        # Progress estimate
        remaining = len(pending) - idx - 1
        avg_time = (time.time() - total_start) / (idx + 1)
        eta = avg_time * remaining
        print(f"ETA for remaining {remaining} years: {eta/60:.1f} minutes")
    
    total_elapsed = time.time() - total_start
    print()
    print("=" * 60)
    print(f"ALL COMPLETE - Total time: {total_elapsed/60:.1f} minutes")
    print("=" * 60)


if __name__ == "__main__":
    main()
