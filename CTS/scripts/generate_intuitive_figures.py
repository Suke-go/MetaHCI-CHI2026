"""
Generate more intuitive, paper-friendly figures (separate PDFs) from existing results.

Why this exists (vs priorityA):
  - priorityA is minimal-label / lightweight.
  - this script makes "at-a-glance" versions: representative labels, mean trends, clearer comparisons.

Outputs (in TDA/CTS/figures/intuitive/):
  - int1_pipeline.pdf
  - int2_umap_network_2024.pdf
  - int3_edge_trajectories_intuitive.pdf
  - int4_backtest_comparison.pdf
  - int5_gap_predictive_summary.pdf

Usage:
  python TDA/CTS/scripts/generate_intuitive_figures.py
  python TDA/CTS/scripts/generate_intuitive_figures.py --out-dir figures/intuitive
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR = PROJECT_ROOT / "figures"


def _set_vector_rcparams() -> None:
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["font.size"] = 10


def _ensure_out_dir(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _png_to_pdf(png_path: Path, pdf_path: Path) -> None:
    if not png_path.exists():
        raise FileNotFoundError(f"Missing PNG: {png_path}")
    img = plt.imread(png_path)
    h, w = img.shape[0], img.shape[1]
    aspect = w / max(h, 1)
    fig_w = 8.0
    fig_h = max(3.2, fig_w / max(aspect, 1e-6))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.imshow(img)
    ax.axis("off")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _run_plot_method_output() -> Path:
    """Run the existing pipeline generator via file-path import (works without PYTHONPATH)."""
    import importlib.util

    script_path = PROJECT_ROOT / "scripts" / "plot_method_and_output.py"
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script: {script_path}")
    spec = importlib.util.spec_from_file_location("plot_method_and_output", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec for: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "main"):
        raise AttributeError("plot_method_and_output.py has no `main()`")
    mod.main()
    out = FIG_DIR / "method_output.pdf"
    if not out.exists():
        raise FileNotFoundError(f"Expected output not found: {out}")
    return out


def int1_pipeline(out_dir: Path) -> Path:
    _set_vector_rcparams()
    src = _run_plot_method_output()
    dst = out_dir / "int1_pipeline.pdf"
    shutil.copyfile(src, dst)
    return dst


def int2_umap_network_2024(out_dir: Path) -> Path:
    _set_vector_rcparams()
    src = RESULTS_FIG_DIR / "umap_network_2024.png"
    out = out_dir / "int2_umap_network_2024.pdf"
    _png_to_pdf(src, out)
    return out


def _edge_series_from_prediction_validation(data: dict) -> Tuple[List[int], Dict[str, List[float]]]:
    edge_data = data.get("edge_data", {}) or {}
    years_set = set()
    for series in edge_data.values():
        for y in getattr(series, "keys", lambda: [])():
            try:
                years_set.add(int(y))
            except Exception:
                continue
    years = sorted(years_set)
    by_edge: Dict[str, List[float]] = {}
    for edge, series in edge_data.items():
        vals = [float(series.get(str(y), np.nan)) for y in years]
        by_edge[str(edge)] = vals
    return years, by_edge


def _mean_curve(edges: List[str], by_edge: Dict[str, List[float]]) -> np.ndarray:
    arrs = []
    for e in edges:
        ys = np.asarray(by_edge.get(e, []), dtype=float)
        if ys.size:
            arrs.append(ys)
    if not arrs:
        return np.array([])
    mat = np.vstack(arrs)
    return np.nanmean(mat, axis=0)


def int3_edge_trajectories_intuitive(out_dir: Path, label_top_k: int = 6) -> Path:
    """
    More intuitive trajectory view:
      - plots all lines faintly by bucket
      - overlays bucket mean as thick line
      - labels a few representative edges (top-k by final score per bucket)
    """
    _set_vector_rcparams()
    src = RESULTS_DIR / "prediction_validation.json"
    data = _read_json(src)
    years, by_edge = _edge_series_from_prediction_validation(data)
    xs = np.arange(len(years))

    buckets = [
        ("correct", [str(x) for x in (data.get("correct", []) or [])], "0.15"),
        ("uncertain", [str(x) for x in (data.get("uncertain", []) or [])], "#B7791F"),
        ("incorrect", [str(x) for x in (data.get("incorrect", []) or [])], "#D64550"),
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.4))

    for name, edges, color in buckets:
        # faint individual trajectories
        for e in edges:
            ys = np.asarray(by_edge.get(e, []), dtype=float)
            if ys.size != len(years):
                continue
            ax.plot(xs, ys, color=color, alpha=0.18, linewidth=1.2)

        # mean curve
        mean = _mean_curve(edges, by_edge)
        if mean.size == len(years):
            ax.plot(xs, mean, color=color, alpha=0.95, linewidth=3.0, label=name)

        # representative labels: top-k by final score
        scored = []
        for e in edges:
            ys = np.asarray(by_edge.get(e, []), dtype=float)
            if ys.size != len(years):
                continue
            y_last = ys[-1]
            if np.isfinite(y_last):
                scored.append((float(y_last), e, ys))
        scored.sort(reverse=True, key=lambda t: t[0])
        for _, e, ys in scored[: max(0, int(label_top_k))]:
            ax.plot(xs, ys, color=color, alpha=0.55, linewidth=2.0)
            ax.text(xs[-1] + 0.06, ys[-1], e, fontsize=8, color=color, va="center")

    ax.set_xticks(xs)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_xlim(xs.min() - 0.2, xs.max() + 0.9)  # room for labels
    ax.set_ylabel("score")
    ax.grid(True, axis="y", alpha=0.2, linestyle="--")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    out = out_dir / "int3_edge_trajectories_intuitive.pdf"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def int4_backtest_comparison(out_dir: Path) -> Path:
    """
    Rolling backtest comparison as connected dot plots (more glanceable than grouped bars).
    """
    _set_vector_rcparams()
    src = RESULTS_DIR / "rolling_backtest_results.json"
    rows = json.loads(src.read_text(encoding="utf-8"))
    windows = sorted({r["window"] for r in rows})
    methods = sorted({r["method"] for r in rows})

    g = {(r["window"], r["method"]): float(r["growing_rate"]) for r in rows}
    e = {(r["window"], r["method"]): float(r["emerging_rate"]) for r in rows}

    x = np.arange(len(windows))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 5.4), sharex=True)
    palette = ["0.35", "#4C78A8", "#D64550", "#72B7B2", "#F58518"]

    for i, m in enumerate(methods):
        color = palette[i % len(palette)]
        yg = np.array([g.get((w, m), np.nan) for w in windows], dtype=float)
        ye = np.array([e.get((w, m), np.nan) for w in windows], dtype=float)
        ax1.plot(x, yg, marker="o", linewidth=2.0, color=color, alpha=0.9, label=m)
        ax2.plot(x, ye, marker="o", linewidth=2.0, color=color, alpha=0.9)

    for ax, ylabel in [(ax1, "growing"), (ax2, "emerging")]:
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.2, linestyle="--")

    ax2.set_xticks(x)
    ax2.set_xticklabels(windows, rotation=15, ha="right")
    ax1.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")

    out = out_dir / "int4_backtest_comparison.pdf"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def int5_gap_predictive_summary(out_dir: Path) -> Path:
    """
    Gap predictive summary: per-topic correlations (count/growth) with significance marker.
    Uses `results/figures/gap_predictive_results.json`.
    """
    _set_vector_rcparams()
    src = RESULTS_FIG_DIR / "gap_predictive_results.json"
    data = _read_json(src)
    topics = list(data.keys())

    corr_count = np.array([float(data[t]["correlation_with_count"]) for t in topics], dtype=float)
    p_count = np.array([float(data[t]["p_value_count"]) for t in topics], dtype=float)
    corr_growth = np.array([float(data[t]["correlation_with_growth"]) for t in topics], dtype=float)
    p_growth = np.array([float(data[t]["p_value_growth"]) for t in topics], dtype=float)

    y = np.arange(len(topics))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)

    def _bars(ax: plt.Axes, corr: np.ndarray, p: np.ndarray, title: str) -> None:
        colors = np.where(corr >= 0, "#4C78A8", "#D64550")
        ax.barh(y, corr, color=colors, alpha=0.85)
        ax.axvline(0, color="0.2", linewidth=1.0)
        # mark significant with a dot at bar end
        for yi, c, pv in zip(y, corr, p):
            if pv < 0.05:
                ax.plot([c], [yi], marker="o", color="0.05", markersize=5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlim(-0.6, 0.6)
        ax.grid(True, axis="x", alpha=0.2, linestyle="--")

    _bars(ax1, corr_count, p_count, "corr(count)")
    _bars(ax2, corr_growth, p_growth, "corr(growth)")

    ax1.set_yticks(y)
    ax1.set_yticklabels(topics)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])

    out = out_dir / "int5_gap_predictive_summary.pdf"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def generate_all(out_dir: Path) -> List[Path]:
    out_dir = _ensure_out_dir(out_dir)
    outputs: List[Path] = []
    outputs.append(int1_pipeline(out_dir))
    outputs.append(int2_umap_network_2024(out_dir))
    outputs.append(int3_edge_trajectories_intuitive(out_dir))
    outputs.append(int4_backtest_comparison(out_dir))
    outputs.append(int5_gap_predictive_summary(out_dir))
    return outputs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="figures/intuitive")
    p.add_argument("--label-top-k", type=int, default=6)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = PROJECT_ROOT / args.out_dir
    outputs = generate_all(out_dir)
    print("Saved:")
    for p in outputs:
        print(f"- {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()


