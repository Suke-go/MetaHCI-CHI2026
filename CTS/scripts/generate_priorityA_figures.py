"""
Generate Priority-A paper figures (six separate files) from existing, lightweight assets.

Outputs (in TDA/CTS/figures/priorityA/):
  - figA1_pipeline.pdf
  - figA2_trajectory_edges.pdf
  - figA3_backtest_rates.pdf
  - figA4_topic_prediction_summary.pdf
  - figA5_regression.pdf
  - figA6_failure_modes.pdf

Design goals:
  - minimal labels (paper-friendly, language-agnostic)
  - no heavy recomputation (reuse results/*.json and results/figures/*.png)

Usage:
  python TDA/CTS/scripts/generate_priorityA_figures.py
  python TDA/CTS/scripts/generate_priorityA_figures.py --out-dir figures/priorityA
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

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
    # figure size derived from image aspect ratio; keep it simple and clean.
    h, w = img.shape[0], img.shape[1]
    aspect = w / max(h, 1)
    fig_w = 7.5
    fig_h = max(3.0, fig_w / max(aspect, 1e-6))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.imshow(img)
    ax.axis("off")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _import_and_run_plot_method_output() -> Path:
    """
    Reuse the existing pipeline+output-card generator.
    Returns the generated PDF path (figures/method_output.pdf).
    """
    # Import by file path so this script works when run directly (no PYTHONPATH/package install).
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


def figA1_pipeline(out_dir: Path) -> Path:
    src = _import_and_run_plot_method_output()
    dst = out_dir / "figA1_pipeline.pdf"
    shutil.copyfile(src, dst)
    return dst


def _edge_series_from_prediction_validation(data: dict) -> Tuple[List[int], Dict[str, List[float]]]:
    edge_data = data.get("edge_data", {}) or {}
    # collect all years that appear anywhere; keep deterministic ordering
    years_set = set()
    for _, series in edge_data.items():
        for y in series.keys():
            try:
                years_set.add(int(y))
            except Exception:
                continue
    years = sorted(years_set)
    by_edge: Dict[str, List[float]] = {}
    for edge, series in edge_data.items():
        vals = []
        for y in years:
            vals.append(float(series.get(str(y), np.nan)))
        by_edge[str(edge)] = vals
    return years, by_edge


def _plot_edge_trajectories(
    *,
    years: List[int],
    edges: Iterable[str],
    by_edge: Dict[str, List[float]],
    edge_color: str,
    alpha: float,
    linewidth: float,
    label_at_end: bool,
    ax: plt.Axes,
) -> None:
    xs = np.arange(len(years))
    for e in edges:
        ys = np.asarray(by_edge.get(e, []), dtype=float)
        if ys.size != len(years):
            continue
        ax.plot(xs, ys, color=edge_color, alpha=alpha, linewidth=linewidth)
        if label_at_end and len(years) > 0:
            y_last = ys[-1]
            if np.isfinite(y_last):
                ax.text(
                    xs[-1] + 0.06,
                    y_last,
                    e,
                    fontsize=8,
                    color=edge_color,
                    alpha=min(1.0, alpha + 0.2),
                    va="center",
                )


def figA2_trajectory_edges(out_dir: Path) -> Path:
    """
    Trajectory visualization from `results/prediction_validation.json`.
    Uses the edge-level series (2015/2020/2024) and colors by correctness bucket.
    """
    _set_vector_rcparams()
    src = RESULTS_DIR / "prediction_validation.json"
    data = _read_json(src)
    years, by_edge = _edge_series_from_prediction_validation(data)

    correct = [str(x) for x in (data.get("correct", []) or [])]
    incorrect = [str(x) for x in (data.get("incorrect", []) or [])]
    uncertain = [str(x) for x in (data.get("uncertain", []) or [])]

    fig, ax = plt.subplots(figsize=(7.8, 4.2))

    # minimal legend: 3 buckets only
    _plot_edge_trajectories(
        years=years,
        edges=correct,
        by_edge=by_edge,
        edge_color="0.15",
        alpha=0.35,
        linewidth=1.2,
        label_at_end=False,
        ax=ax,
    )
    _plot_edge_trajectories(
        years=years,
        edges=uncertain,
        by_edge=by_edge,
        edge_color="#B7791F",
        alpha=0.55,
        linewidth=1.5,
        label_at_end=False,
        ax=ax,
    )
    _plot_edge_trajectories(
        years=years,
        edges=incorrect,
        by_edge=by_edge,
        edge_color="#D64550",
        alpha=0.75,
        linewidth=1.8,
        label_at_end=False,
        ax=ax,
    )

    xs = np.arange(len(years))
    ax.set_xticks(xs)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_xlim(xs.min() - 0.2, xs.max() + 0.2)

    ax.grid(True, axis="y", alpha=0.2, linestyle="--")
    # keep label minimal / language-agnostic
    ax.set_ylabel("score")

    # compact legend
    handles = [
        plt.Line2D([0], [0], color="0.15", linewidth=2, label="correct"),
        plt.Line2D([0], [0], color="#B7791F", linewidth=2, label="uncertain"),
        plt.Line2D([0], [0], color="#D64550", linewidth=2, label="incorrect"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="upper left")

    out = out_dir / "figA2_trajectory_edges.pdf"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def figA6_failure_modes(out_dir: Path) -> Path:
    """
    Failure analysis: highlight only incorrect edges, label each at the final year.
    """
    _set_vector_rcparams()
    src = RESULTS_DIR / "prediction_validation.json"
    data = _read_json(src)
    years, by_edge = _edge_series_from_prediction_validation(data)
    incorrect = [str(x) for x in (data.get("incorrect", []) or [])]

    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    _plot_edge_trajectories(
        years=years,
        edges=incorrect,
        by_edge=by_edge,
        edge_color="#D64550",
        alpha=0.9,
        linewidth=2.2,
        label_at_end=True,
        ax=ax,
    )

    xs = np.arange(len(years))
    ax.set_xticks(xs)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_xlim(xs.min() - 0.2, xs.max() + 0.9)  # space for end labels

    ax.grid(True, axis="y", alpha=0.2, linestyle="--")
    ax.set_ylabel("score")

    out = out_dir / "figA6_failure_modes.pdf"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def figA3_backtest_rates(out_dir: Path) -> Path:
    """
    Quantitative trajectory: rolling backtest (method × window) for two metrics.
    """
    _set_vector_rcparams()
    src = RESULTS_DIR / "rolling_backtest_results.json"
    rows = json.loads(src.read_text(encoding="utf-8"))
    # rows: [{window, method, growing_rate, emerging_rate}, ...]
    windows = sorted({r["window"] for r in rows})
    methods = sorted({r["method"] for r in rows})

    # build lookup
    g = {(r["window"], r["method"]): float(r["growing_rate"]) for r in rows}
    e = {(r["window"], r["method"]): float(r["emerging_rate"]) for r in rows}

    x = np.arange(len(windows))
    width = 0.8 / max(len(methods), 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 5.6), sharex=True)

    palette = ["0.55", "#4C78A8", "#D64550", "#72B7B2", "#F58518"]
    for i, m in enumerate(methods):
        offs = (i - (len(methods) - 1) / 2) * width
        color = palette[i % len(palette)]
        ax1.bar(x + offs, [g.get((w, m), np.nan) for w in windows], width=width, color=color, alpha=0.85, label=m)
        ax2.bar(x + offs, [e.get((w, m), np.nan) for w in windows], width=width, color=color, alpha=0.85)

    ax1.set_ylim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax1.set_ylabel("growing")
    ax2.set_ylabel("emerging")
    ax2.set_xticks(x)
    ax2.set_xticklabels(windows, rotation=15, ha="right")
    ax1.grid(True, axis="y", alpha=0.2, linestyle="--")
    ax2.grid(True, axis="y", alpha=0.2, linestyle="--")
    ax1.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")

    out = out_dir / "figA3_backtest_rates.pdf"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def figA4_topic_prediction_summary(out_dir: Path) -> Path:
    """
    Classification summary from `results/prediction_validation_named_topics.json`.
    Minimal: a single bar showing correct vs incorrect, with accuracy as text.
    """
    _set_vector_rcparams()
    src = RESULTS_DIR / "prediction_validation_named_topics.json"
    data = _read_json(src)
    preds = data.get("predictions", []) or []
    correct = sum(1 for p in preds if bool(p.get("correct")))
    total = int(data.get("total", len(preds)))
    incorrect = max(total - correct, 0)
    acc = float(data.get("accuracy", (correct / total * 100) if total else 0.0))

    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    ax.bar([0], [correct], color="0.15", width=0.6, label="correct")
    ax.bar([0], [incorrect], bottom=[correct], color="#D64550", width=0.6, alpha=0.75, label="incorrect")

    ax.set_xlim(-0.8, 0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    ax.text(0, correct / 2, f"{correct}", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
    if incorrect > 0:
        ax.text(0, correct + incorrect / 2, f"{incorrect}", ha="center", va="center", color="white", fontsize=12, fontweight="bold")

    ax.text(
        0.99,
        0.02,
        f"acc={acc:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        color="0.25",
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    out = out_dir / "figA4_topic_prediction_summary.pdf"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def figA5_regression(out_dir: Path) -> Path:
    """
    Reuse an existing regression-related PNG and wrap to PDF.
    Priority:
      1) results/figures/gap_predictive_analysis.png
      2) results/figures/deconfounded/h1_size_regression.png
    """
    _set_vector_rcparams()
    cand1 = RESULTS_FIG_DIR / "gap_predictive_analysis.png"
    cand2 = RESULTS_FIG_DIR / "deconfounded" / "h1_size_regression.png"
    src = cand1 if cand1.exists() else cand2
    if not src.exists():
        raise FileNotFoundError(f"Missing regression PNG candidates: {cand1} and {cand2}")
    out = out_dir / "figA5_regression.pdf"
    _png_to_pdf(src, out)
    return out


def generate_all(out_dir: Path) -> List[Path]:
    out_dir = _ensure_out_dir(out_dir)
    outputs: List[Path] = []
    outputs.append(figA1_pipeline(out_dir))
    outputs.append(figA2_trajectory_edges(out_dir))
    outputs.append(figA3_backtest_rates(out_dir))
    outputs.append(figA4_topic_prediction_summary(out_dir))
    outputs.append(figA5_regression(out_dir))
    outputs.append(figA6_failure_modes(out_dir))
    return outputs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="figures/priorityA")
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


