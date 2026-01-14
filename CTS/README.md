# TDA-CTS: Computational Time Series for HCI Literature Analysis

位相的データ解析（TDA）と因果推論による HCI 研究の系譜分析

## Overview

本プロジェクトは、HCI分野の学術文献における概念の進化とその因果メカニズムを解明するための計算科学的フレームワークを実装する。

### 主要技術

1. **TWEC (Temporal Word Embeddings with a Compass)**: 時系列アライメント付き単語埋め込み
2. **TDA (Topological Data Analysis)**: 意味空間のトポロジー特徴抽出
3. **J-PCMCI+**: 多重コンテキスト因果探索
4. **Simplicial Closure**: 高次ネットワークリンク予測

## Project Structure

```
CTS/
├── pyproject.toml          # Project dependencies (uv)
├── README.md
├── paper/                  # CHI manuscripts / poster / review notes
├── figures/                # Paper-ready figures (tracked)
├── config/
│   └── venues.yaml         # OpenAlex Venue IDs
├── src/
│   ├── __init__.py
│   ├── phase1_collection/  # OpenAlex data harvesting
│   ├── phase2_embeddings/  # TWEC implementation
│   ├── phase3_topology/    # TDA & variable generation
│   └── phase4_causal/      # J-PCMCI+ & backtest
├── cache/                  # Regenerable caches (ignored)
├── data/
│   ├── raw/                # OpenAlex JSON
│   ├── corpus/             # Normalized text
│   └── panel/              # Panel data for J-PCMCI+
├── models/
│   ├── compass.model       # Gensim Compass model
│   └── slices/             # Year-specific embeddings
├── results/
│   ├── topology/           # Persistence landscapes
│   ├── causal/             # Causal graphs
│   └── backtest/           # Validation results
├── scripts/                # One-off analysis / figure generation
└── notebooks/              # Analysis notebooks
```

## Installation

```bash
# Clone and setup
cd TDA/CTS

# Install with uv
uv venv
uv pip install -e .

# Install scispaCy model
uv pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_scibert-0.5.4.tar.gz
```

## Usage

```bash
# Phase 1: Data Collection
python -m src.phase1_collection.run_harvest

# Phase 2: TWEC Training
python -m src.phase2_embeddings.train_twec

# Phase 3: TDA Analysis
python -m src.phase3_topology.compute_features

# Phase 4: Causal Inference
python -m src.phase4_causal.run_jpcmci
```

## Teaser figure (CHI EA)

`TDA/CTS/paper/chi_ea.tex` のteaserは、`TDA/CTS/figures/teaser_panels/teaser_{A..F}.png` をタイル配置しています。
以下で **6枚のPNGパネル (A–F)** を再生成できます：

```bash
python TDA/CTS/scripts/generate_teaser_panels.py --out TDA/CTS/figures/teaser_panels
```

このスクリプトは既存の成果物を利用します（`results/tda_baseline_comparison.json`, `models/slices/*.model`, `data/corpus/*.txt`）。

## Key Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `min_count` | 5 | Balance between noise removal and emerging concept detection |
| `τ_max` | 3 | HCI publication cycle (2-3 years) |
| `n_topics` | 50 | J-PCMCI+ statistical power ($T_{eff} = 35 \times 50 = 1750$) |
| `n_landmarks` | 30 | Witness Complex efficiency |

## References

- Di Carlo et al. (2019): TWEC - Temporal Word Embeddings with a Compass
- Runge et al. (2023): Tigramite / J-PCMCI+
- Benson et al. (2018): Simplicial Closure in Social Networks
