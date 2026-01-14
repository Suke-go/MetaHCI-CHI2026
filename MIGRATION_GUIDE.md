# 既存コードの新構造への移行ガイド

## 概要

現在 `TDA/` ディレクトリ直下に配置されているコードを、`STRUCTURE.md` で定義された新しい構造に移行するガイドです。

## 移行マッピング

### 現在の構造 → 新しい構造

```
現在の構造                          新しい構造
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TDA/
├── openalex/                    →  src/phase1_data_harvesting/
│   └── fetch_paper_data.py      →     paper_fetcher.py（統合）
│                                      source_resolver.py（新規作成）
│                                      text_reconstructor.py（関数抽出）
│
├── embeddings/                  →  src/phase2_network_modeling/
│   ├── compute_embeddings.py    →     embeddings.py
│   └── similarity.py            →     similarity.py
│
└── utils/                       →  src/utils/
    └── env.py                   →     env.py（そのまま）
```

## 移行手順

### Step 1: 新しいディレクトリ構造の作成

```bash
cd TDA

# 新しいディレクトリ構造を作成
mkdir -p src/{phase1_data_harvesting,phase2_network_modeling,phase3_void_detection,phase4_insights,utils,pipeline}
mkdir -p tests/{unit,integration,fixtures}
mkdir -p scripts
mkdir -p notebooks
mkdir -p docs
```

### Step 2: Phase 1 コードの移行

```bash
# openalex/fetch_paper_data.py を分割・移動
# - source_resolver.py: Source ID解決機能
# - paper_fetcher.py: 論文データ取得機能
# - text_reconstructor.py: アブストラクト復元機能（関数のみ）

# 既存の fetch_paper_data.py から必要な関数を抽出
```

**変更点**:
- `rebuild_openalex_abstract()` → `src/phase1_data_harvesting/text_reconstructor.py`
- Source ID解決機能を独立したモジュールに

### Step 3: Phase 2 コードの移行

```bash
# embeddings/ 配下のファイルを移動
cp embeddings/compute_embeddings.py src/phase2_network_modeling/embeddings.py
cp embeddings/similarity.py src/phase2_network_modeling/similarity.py
```

**変更点**:
- インポートパスの修正
- `utils.env` への依存を確認

### Step 4: Utils の移行

```bash
# utils/ はそのまま移動
cp -r utils/* src/utils/
```

### Step 5: 既存ファイルの更新

既存ファイルのインポートパスを新しい構造に合わせて修正：

```python
# 修正前
from embeddings.compute_embeddings import compute_paper_embeddings

# 修正後
from src.phase2_network_modeling.embeddings import compute_paper_embeddings
```

### Step 6: 設定ファイルの追加

```bash
# config/ ディレクトリに設定ファイルを配置
# - venues.yaml: 既に作成済み
# - tda_params.yaml: 既に作成済み
```

### Step 7: テストの作成

```bash
# tests/test_structure.py を参考に、各モジュールのテストを作成
# - tests/unit/test_embeddings.py
# - tests/unit/test_similarity.py
# - tests/integration/test_phase1.py
# など
```

## 互換性の維持

一時的に、既存のコードが動作するよう、シンボリックリンクまたはラッパーモジュールを作成することも可能です：

```python
# TDA/openalex/fetch_paper_data.py (ラッパー)
from src.phase1_data_harvesting.paper_fetcher import *
# 既存コードとの互換性を維持
```

## 検証

移行後、以下を実行して動作を確認：

```bash
# テスト実行
pytest tests/

# Phase 1の実行テスト
python scripts/run_phase1.py --venue chi --years 2023-2023 --dry-run

# 検証スクリプト
python scripts/validate_results.py --phase 1
```

## 注意事項

1. **段階的な移行**: 一度に全部移行せず、フェーズごとに移行して検証
2. **バックアップ**: 移行前に既存コードのバックアップを取る
3. **Git管理**: 移行はブランチを切って実施し、問題なければマージ

## 完了後のクリーンアップ

移行が完了し、動作確認が取れたら：

```bash
# 古いディレクトリを削除（慎重に！）
# rm -rf openalex/ embeddings/ （utils/は既に移動済み）

# ただし、まだ参照されている場合は残す
```






