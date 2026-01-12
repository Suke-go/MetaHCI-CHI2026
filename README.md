# TDA (Topological Data Analysis) Directory

このディレクトリには、**Topological Void Scouting**手法の実装に活用可能な既存のコードを集約しています。

This directory contains reusable code from the WISSpectrrum project that can be leveraged for implementing Topological Void Scouting.

## 📚 ドキュメント

実装を開始する前に、以下を必ず読んでください：

1. **`IMPLEMENTATION_PLAN.md`** - 詳細な実装計画とフェーズ別のタスク
2. **`STRUCTURE.md`** - ディレクトリ構成の詳細説明
3. **`REPORT_ANALYSIS.md`** (ルートディレクトリ) - レポート内容の分析結果

## 🏗️ プロジェクト構造

詳細は `STRUCTURE.md` を参照してください。

```
TDA/
├── config/          # 設定ファイル（venues.yaml, tda_params.yaml）
├── src/             # ソースコード（フェーズ別に分割）
├── tests/           # テストコード
├── data/            # データファイル（.gitignore対象）
├── results/         # 分析結果（.gitignore対象）
├── reports/         # 生成レポート
├── scripts/         # 実行スクリプト
└── notebooks/       # Jupyter Notebooks
```

## ディレクトリ構成

```
TDA/
├── openalex/          # OpenAlex API連携コード
│   └── fetch_paper_data.py  # 論文データ取得、abstract_inverted_index復元
├── embeddings/        # 埋め込み計算
│   ├── compute_embeddings.py  # Gemini APIによる埋め込み計算
│   └── similarity.py          # コサイン類似度・距離行列計算
├── ccs/              # CCS分類関連（構造的距離計算に使用）
├── citation/         # 引用ネットワーク構築（部分的）
├── utils/            # ユーティリティ関数
│   └── env.py        # 環境変数管理
└── README.md         # このファイル
```

## 使えそうな実装（レポート分析より）

### ✅ 実装済み・活用可能

1. **OpenAlex API連携** (`openalex/fetch_paper_data.py`)
   - ✅ `abstract_inverted_index`の復元処理 (`rebuild_openalex_abstract()`)
   - ✅ `primary_location.source.id`対応
   - ✅ Cursorベースのページネーション
   - ✅ レポートの「Step 1.1-1.3」に対応

2. **埋め込み計算** (`embeddings/compute_embeddings.py`)
   - ✅ Gemini Embedding API使用
   - ✅ バッチ処理とレート制限対応
   - ✅ 論文テキスト（title + abstract）からの埋め込み生成
   - ✅ レポートの「Step 2.1: Semantic Similarity Network」の基盤

3. **類似度計算** (`embeddings/similarity.py`)
   - ✅ コサイン類似度計算
   - ✅ 類似度→距離変換 (`similarity_to_distance()`)
   - ✅ 距離行列計算（Vietoris-Rips複体構築の準備）

### ⚠️ 部分的に活用可能

4. **CCS分類** (未コピー、必要に応じて追加)
   - 構造的距離計算の参考実装あり
   - ただし、TDAでは位相的距離が主なので、参考程度

5. **引用ネットワーク** (未コピー、必要に応じて追加)
   - 基本的な引用インデックス構築の実装あり（アーカイブ済み）
   - レポートの「Citation Scaffold Construction」の参考に

### ❌ 未実装（要開発）

1. **永続的ホモロジー** - GUDHI/Ripserライブラリの導入が必要
2. **単体複体構築** - Vietoris-Rips複体の構築コード
3. **Topological Void検出** - $H_2$ Voidの特定アルゴリズム

## 使用方法

### 1. 環境変数の設定

`.env`ファイルに以下を設定:

```bash
GEMINI_API_KEY=your-gemini-api-key
```

### 2. OpenAlexから論文データを取得

```bash
python TDA/openalex/fetch_paper_data.py \
  --query "human-computer interaction" \
  --filter "primary_location.source.id:S12345678" \
  --max-results 100 \
  --output TDA/data/papers.json
```

### 3. 論文の埋め込みを計算

```python
from TDA.embeddings.compute_embeddings import compute_paper_embeddings
import json

# 論文データを読み込む
with open("TDA/data/papers.json") as f:
    papers = json.load(f)

# 埋め込みを計算
embeddings = compute_paper_embeddings(papers)

# 距離行列を計算（Vietoris-Rips複体構築の準備）
from TDA.embeddings.similarity import compute_distance_matrix
distance_matrix = compute_distance_matrix(embeddings, metric="cosine")
```

## 🚀 クイックスタート

### 1. 環境セットアップ

```bash
# 依存関係のインストール
pip install -r requirements.txt

# GUDHIまたはRipserのインストール（TDA計算用）
pip install gudhi
# または
pip install ripser

# 環境変数の設定
echo "GEMINI_API_KEY=your-key" > .env
echo "OPENALEX_EMAIL=your-email@example.com" >> .env
```

### 2. 設定ファイルの確認

- `config/venues.yaml` - 分析対象カンファレンスの設定
- `config/tda_params.yaml` - TDAパラメータの設定

### 3. Phase 1: データ収集の実行

```bash
# CHI論文のみ取得（テスト用）
python scripts/run_phase1.py --venue chi --years 2021-2023

# 全カンファレンスから取得
python scripts/run_phase1.py --all-venues --years 2021-2026
```

### 4. 結果の検証

```bash
# 全フェーズの検証
python scripts/validate_results.py --phase all

# Phase 1のみ検証
python scripts/validate_results.py --phase 1
```

## 📋 実装ロードマップ

### MVP (Minimum Viable Product)
1. ✅ Phase 0: 基盤整備（完了）
2. ⏳ Phase 1: データ収集（CHI, NeurIPSの2カンファレンス）
3. ⏳ Phase 2.1: 意味的距離行列の構築
4. ⏳ Phase 2.3: Vietoris-Rips複体構築
5. ⏳ Phase 3.1: 永続的ホモロジー計算（$H_2$）
6. ⏳ Phase 3.2: Top-K Void抽出

詳細は `IMPLEMENTATION_PLAN.md` を参照してください。

## 🔍 検証戦略

各フェーズで以下の検証を実施：

1. **ユニットテスト** - 各関数・モジュールの単体テスト
2. **統合テスト** - エンドツーエンドのパイプラインテスト
3. **検証スクリプト** - `scripts/validate_results.py` で結果を自動検証
4. **検証レポート** - `reports/validation/` に検証結果を保存

詳細は `tests/test_structure.py` を参照してください。

## 参考文献

- **レポート**: `REPORT_ANALYSIS.md` - 詳細な分析結果と実装ロードマップ
- **元の実装**: `Pre-Processing/` - コピー元のコード

## ライセンス

元のWISSpectrrumプロジェクトと同じライセンスに従います。

