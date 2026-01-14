# クイックリファレンス

実装時に頻繁に参照する情報をまとめています。

## ファイル構造

```
TDA/
├── config/              # 設定ファイル
│   ├── venues.yaml      # カンファレンス定義
│   └── tda_params.yaml  # TDAパラメータ
├── src/                 # ソースコード
│   ├── phase1_*/       # Phase 1実装
│   ├── phase2_*/       # Phase 2実装
│   ├── phase3_*/       # Phase 3実装
│   └── utils/          # ユーティリティ
├── tests/              # テスト
├── scripts/            # 実行スクリプト
└── data/               # データ（.gitignore）
```

## 主要な設定値

### TDAパラメータ (`config/tda_params.yaml`)

```yaml
simplicial_complex:
  max_dimension: 3        # 最大次元（2-simplexまで）
  num_steps: 100          # フィルトレーションステップ数

void_detection:
  dimensions: [0, 1, 2]   # 計算するホモロジー次元
  min_persistence: 0.1    # 最小持続性
  top_k: 10               # Top-K Void
```

### カンファレンス設定 (`config/venues.yaml`)

```yaml
venues:
  chi:
    years: [2021, 2022, 2023, 2024, 2025, 2026]
    priority: 1
```

## 主要な関数・クラス

### Phase 1: Data Harvesting

```python
# Source ID解決
from src.phase1_data_harvesting.source_resolver import resolve_source_ids
source_ids = resolve_source_ids(config)

# 論文取得
from src.phase1_data_harvesting.paper_fetcher import fetch_papers
papers = fetch_papers(source_ids, venues, start_year, end_year)

# アブストラクト復元
from src.phase1_data_harvesting.text_reconstructor import rebuild_abstract
abstract = rebuild_abstract(abstract_inverted_index)
```

### Phase 2: Network Modeling

```python
# 埋め込み計算
from src.phase2_network_modeling.embeddings import compute_paper_embeddings
embeddings = compute_paper_embeddings(papers)

# 距離行列計算
from src.phase2_network_modeling.similarity import compute_distance_matrix
distance_matrix = compute_distance_matrix(embeddings, metric="cosine")

# Vietoris-Rips複体構築
from src.phase2_network_modeling.simplicial_complex import build_vietoris_rips
complex = build_vietoris_rips(distance_matrix, max_dimension=3)
```

### Phase 3: Void Detection

```python
# 永続的ホモロジー計算
from src.phase3_void_detection.persistent_homology import compute_persistence
diagrams = compute_persistence(complex, dimensions=[0, 1, 2])

# Void抽出
from src.phase3_void_detection.persistence_filter import extract_top_k_voids
voids = extract_top_k_voids(diagrams[2], top_k=10, min_persistence=0.1)

# 境界分析
from src.phase3_void_detection.boundary_analysis import analyze_boundaries
boundaries = analyze_boundaries(voids, complex, papers)
```

## OpenAlex API

### 重要な注意点

1. **`host_venue`は廃止済み**: `primary_location.source.id`を使用
2. **2ステップ方式**: `/sources`でSource ID解決 → `/works`でフィルタリング
3. **`abstract_inverted_index`**: テキスト復元が必要

### APIエンドポイント

```python
# Source ID解決
GET https://api.openalex.org/sources?search={query}

# 論文取得
GET https://api.openalex.org/works?filter=primary_location.source.id:{source_id}|...
```

## 距離・類似度の関係

```python
# 類似度 → 距離
similarity = cosine_similarity(emb1, emb2)  # [0, 1]
distance = 1.0 - similarity                 # [0, 1]

# 距離行列の性質
assert np.allclose(distance_matrix, distance_matrix.T)  # 対称性
assert np.all(distance_matrix >= 0)                     # 非負性
assert np.all(np.diag(distance_matrix) == 0)            # 対角が0
```

## Persistence Diagram

```python
# PDは (birth, death) のペアのリスト
persistence_diagram = [
    (birth_0, death_0),
    (birth_1, death_1),
    ...
]

# Persistence = Death - Birth
persistence = [death - birth for birth, death in persistence_diagram]

# 持続性フィルタリング
significant = [pd for pd in persistence_diagram if (pd[1] - pd[0]) > min_persistence]
```

## よくあるエラーと対処法

### 1. `host_venue`パラメータエラー
```
Error: 'host_venue' parameter is deprecated
```
**対処**: `primary_location.source.id`を使用

### 2. メモリ不足
```
MemoryError: Unable to allocate array
```
**対処**: 
- `tda_params.yaml`の`max_simplices`を減らす
- データサイズを削減
- バッチ処理を実装

### 3. 距離行列が非対称
```
AssertionError: Distance matrix is not symmetric
```
**対処**: 距離計算時に明示的に対称化
```python
distance_matrix = (distance_matrix + distance_matrix.T) / 2
```

### 4. Persistenceが負
```
ValueError: Persistence must be non-negative
```
**対処**: Birth < Death を確認、PD生成ロジックを確認

## 実行コマンド

```bash
# Phase 1実行
python scripts/run_phase1.py --venue chi --years 2021-2023

# 結果検証
python scripts/validate_results.py --phase all

# テスト実行
pytest tests/

# 特定のテストのみ
pytest tests/unit/test_embeddings.py
```

## 環境変数

```bash
# .env ファイル
GEMINI_API_KEY=your-key
OPENALEX_EMAIL=your-email@example.com
DATA_DIR=./data
RESULTS_DIR=./results
```

## データファイルの場所

```
data/
├── raw/                    # 生データ（OpenAlex取得）
│   └── papers_*.jsonl
├── processed/              # 処理済みデータ
│   ├── embeddings/
│   ├── networks/
│   └── filtrations/
└── metadata/               # メタデータ
    └── source_ids.json

results/
├── persistence_diagrams/   # PD可視化
├── voids/                  # Void検出結果
└── networks/               # ネットワーク可視化
```

## 参考リンク

- **GUDHI**: https://gudhi.inria.fr/
- **Ripser**: https://ripser.scikit-tda.org/
- **OpenAlex API**: https://docs.openalex.org/
- **レポート**: `REPORT_ANALYSIS.md` (ルートディレクトリ)






