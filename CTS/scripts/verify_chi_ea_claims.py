"""
Verify that key claims in `chi_ea.tex` are backed by tracked artifacts.

This script is intentionally lightweight:
- It does NOT attempt to re-run the full pipeline.
- It checks file references (figures) exist.
- It extracts key aggregate numbers from existing results artifacts and compares to the
  rounded values reported in the manuscript.

Run:
  cd TDA/CTS
  python scripts/verify_chi_ea_claims.py
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEX_PATH = PROJECT_ROOT / "chi_ea.tex"
REVISED_EVAL_PATH = PROJECT_ROOT / "results" / "revised_evaluation" / "multi_window_evaluation.json"
NULL_PATH = PROJECT_ROOT / "results" / "degree_preserving_null_results.json"
SENSITIVITY_PATH = PROJECT_ROOT / "results" / "sensitivity_analysis.json"


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    message: str


def _round2(x: float) -> float:
    return round(float(x) + 1e-12, 2)


def _extract_includegraphics_paths(tex: str) -> Tuple[str, ...]:
    # Matches: \includegraphics[...]{path}
    pattern = r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}"
    return tuple(re.findall(pattern, tex))


def check_figure_paths() -> CheckResult:
    tex = TEX_PATH.read_text(encoding="utf-8", errors="ignore")
    paths = _extract_includegraphics_paths(tex)
    missing = []
    for p in paths:
        # LaTeX paths in this project are relative to TDA/CTS
        fp = PROJECT_ROOT / p
        if not fp.exists():
            missing.append(p)
    if missing:
        return CheckResult(
            ok=False,
            message=f"Missing figure assets referenced by chi_ea.tex: {missing}",
        )
    return CheckResult(ok=True, message=f"All {len(paths)} \\includegraphics assets exist.")


def _read_tail(path: Path, max_bytes: int = 400_000) -> str:
    # Read only the tail to avoid loading the huge JSON into memory.
    size = path.stat().st_size
    with path.open("rb") as f:
        if size > max_bytes:
            f.seek(-max_bytes, os.SEEK_END)
        data = f.read()
    return data.decode("utf-8", errors="ignore")


def _extract_aggregated_means_from_revised_eval() -> Dict[str, float]:
    """
    Extract means from the tail of `multi_window_evaluation.json`.

    Expected keys (per scripts/revised_baseline_comparison.py):
      semantic_under_cooc, triangle_deficit, link_prediction, edge_betweenness,
      louvain_cross, h1_bridges
    """
    tail = _read_tail(REVISED_EVAL_PATH)
    # Narrow to aggregated section if possible
    idx = tail.rfind('"aggregated"')
    if idx != -1:
        tail = tail[idx:]

    def mean_for(method: str) -> Optional[float]:
        # find: "<method>": { "integrated_raw": { "mean": <num>
        m = re.search(
            rf'"{re.escape(method)}"\s*:\s*\{{[\s\S]*?"integrated_raw"\s*:\s*\{{[\s\S]*?"mean"\s*:\s*([0-9.]+)',
            tail,
        )
        return float(m.group(1)) if m else None

    means = {}
    for key in [
        "semantic_under_cooc",
        "triangle_deficit",
        "link_prediction",
        "edge_betweenness",
        "louvain_cross",
        "h1_bridges",
    ]:
        v = mean_for(key)
        if v is not None:
            means[key] = v
    return means


def _extract_n_windows_from_revised_eval() -> Optional[int]:
    tail = _read_tail(REVISED_EVAL_PATH)
    m = re.search(r'"n_windows"\s*:\s*(\d+)', tail)
    return int(m.group(1)) if m else None


def _contains_base_year(year: int) -> bool:
    # Stream scan to avoid loading everything.
    needle = f'"base_year": {year}'
    with REVISED_EVAL_PATH.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if needle in line:
                return True
    return False


def check_table_numbers_against_manuscript() -> CheckResult:
    tex = TEX_PATH.read_text(encoding="utf-8", errors="ignore")

    # Extract table numbers from manuscript
    # Example line: Semantic ... & 8.44\% [5.33\%, 12.00\%] \\
    def extract_tex_pct(method_label: str) -> Optional[float]:
        m = re.search(rf"{re.escape(method_label)}\s*&\s*([0-9.]+)\\%", tex)
        return float(m.group(1)) if m else None

    tex_vals = {
        "semantic_under_cooc": extract_tex_pct(r"Semantic $\times$ Under-cooccurrence"),
        "link_prediction": extract_tex_pct(r"Link Prediction (AA+RA)"),
        "louvain_cross": extract_tex_pct(r"Louvain Cross-Edges"),
        "h1_bridges": extract_tex_pct(r"$H_1$ Boundary (Ours)"),
    }

    extracted = _extract_aggregated_means_from_revised_eval()
    missing = [k for k, v in tex_vals.items() if v is None]
    if missing:
        return CheckResult(ok=False, message=f"Could not parse table values from chi_ea.tex: {missing}")

    mismatches = []
    for key, tex_v in tex_vals.items():
        res_v = extracted.get(key)
        if res_v is None:
            mismatches.append((key, tex_v, None))
            continue
        if _round2(res_v) != _round2(tex_v):
            mismatches.append((key, tex_v, res_v))

    if mismatches:
        return CheckResult(
            ok=False,
            message=f"Table mean mismatch (tex vs results): {mismatches}",
        )

    return CheckResult(
        ok=True,
        message="Key table means in chi_ea.tex match the aggregated means extracted from "
        "results/revised_evaluation/multi_window_evaluation.json (rounded to 2 decimals).",
    )


def check_window_count_claim() -> CheckResult:
    tex = TEX_PATH.read_text(encoding="utf-8", errors="ignore")
    claimed_10 = "10 windows" in tex or "10 rolling windows" in tex
    n_windows = _extract_n_windows_from_revised_eval()
    if n_windows is None:
        return CheckResult(ok=False, message="Could not extract n_windows from multi_window_evaluation.json.")

    has_2019 = _contains_base_year(2019)

    if claimed_10 and n_windows != 10:
        msg = (
            f"Manuscript claims 10 windows, but results artifact reports n_windows={n_windows}. "
            f"Base year 2019 present in artifact: {has_2019}."
        )
        return CheckResult(ok=False, message=msg)

    return CheckResult(ok=True, message=f"Window count looks consistent (n_windows={n_windows}).")


def check_null_model_p_value_direction() -> CheckResult:
    if not NULL_PATH.exists():
        return CheckResult(ok=False, message=f"Missing null results: {NULL_PATH}")
    data = json.loads(NULL_PATH.read_text(encoding="utf-8"))
    obs = float(data["observed_tp"])
    null_values = list(map(float, data["null_values"]))
    n = len(null_values)
    # one-sided lower tail: P(null <= obs)
    count_le = sum(1 for x in null_values if x <= obs)
    p_lower = (1 + count_le) / (1 + n)
    return CheckResult(
        ok=True,
        message=f"Degree-preserving null: observed_tp={obs:.3f}, null_mean={float(data['null_mean']):.3f}, "
        f"computed p_lower=P(null<=obs)={p_lower:.4g} (paper expects this to be small).",
    )


def check_sensitivity_threshold_present() -> CheckResult:
    if not SENSITIVITY_PATH.exists():
        return CheckResult(ok=False, message=f"Missing sensitivity file: {SENSITIVITY_PATH}")
    data = json.loads(SENSITIVITY_PATH.read_text(encoding="utf-8"))
    has_005 = any(abs(float(row.get("threshold", -1)) - 0.05) < 1e-12 for row in data)
    if not has_005:
        return CheckResult(ok=False, message="sensitivity_analysis.json does not contain threshold=0.05 row.")
    return CheckResult(ok=True, message="sensitivity_analysis.json contains threshold=0.05 (as in manuscript).")


def main() -> int:
    checks = [
        ("figures", check_figure_paths()),
        ("table_means", check_table_numbers_against_manuscript()),
        ("window_count", check_window_count_claim()),
        ("null_p", check_null_model_p_value_direction()),
        ("sensitivity", check_sensitivity_threshold_present()),
    ]

    failed = [name for name, res in checks if not res.ok]
    print("=" * 80)
    print("CHI EA CLAIM VERIFICATION")
    print("=" * 80)
    for name, res in checks:
        status = "OK" if res.ok else "FAIL"
        print(f"[{status:4s}] {name}: {res.message}")

    if failed:
        print("\nFAILED CHECKS:", failed)
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


