# ディレクトリ構成詳細

```
TDA/
│
├── README.md                    # プロジェクト概要
├── IMPLEMENTATION_PLAN.md       # 実装計画書（このファイル）
├── STRUCTURE.md                 # ディレクトリ構成説明（このファイル）
├── requirements.txt             # Python依存関係
│
├── config/                      # 設定ファイル
│   ├── venues.yaml              # カンファレンス定義（Name, Search Query等）
│   ├── tda_params.yaml          # TDAパラメータ（フィルトレーション閾値等）
│   └── paths.yaml               # パス設定（出力先等）
│
├── src/                         # ソースコード
│   │
│   ├── phase1_data_harvesting/  # Phase 1: データ収集
│   │   ├── __init__.py
│   │   ├── source_resolver.py   # Step 1.1: Source ID解決
│   │   ├── paper_fetcher.py     # Step 1.2: 論文データ取得
│   │   ├── text_reconstructor.py # Step 1.3: アブストラクト復元
│   │   └── data_validator.py    # データ検証
│   │
│   ├── phase2_network_modeling/ # Phase 2: ネットワークモデリング
│   │   ├── __init__.py
│   │   ├── embeddings.py        # 埋め込み計算（既存を移動）
│   │   ├── similarity.py        # 類似度・距離計算（既存を移動）
│   │   ├── citation_network.py  # Step 2.2: 引用ネットワーク構築
│   │   └── simplicial_complex.py # Step 2.3: Vietoris-Rips複体構築
│   │
│   ├── phase3_void_detection/   # Phase 3: Void検出
│   │   ├── __init__.py
│   │   ├── persistent_homology.py # Step 3.1: 永続的ホモロジー計算
│   │   ├── persistence_filter.py  # Step 3.2: 持続性フィルタリング
│   │   └── boundary_analysis.py   # Step 3.3: 境界分析
│   │
│   ├── phase4_insights/         # Phase 4: インサイト生成
│   │   ├── __init__.py
│   │   ├── void_interpreter.py  # Voidの意味的解釈
│   │   ├── paper_generator.py   # 仮想論文構想生成
│   │   └── report_generator.py  # レポート生成
│   │
│   ├── utils/                   # ユーティリティ
│   │   ├── __init__.py
│   │   ├── env.py               # 環境変数管理（既存）
│   │   ├── config_loader.py     # 設定ファイル読み込み
│   │   ├── logger.py            # ロギング設定
│   │   └── cache.py             # キャッシュ管理
│   │
│   └── pipeline/                # パイプライン統合
│       ├── __init__.py
│       ├── orchestrator.py      # メインパイプライン実行
│       └── phase_runner.py      # フェーズ別実行
│
├── tests/                       # テスト
│   ├── __init__.py
│   │
│   ├── unit/                    # ユニットテスト
│   │   ├── test_source_resolver.py
│   │   ├── test_embeddings.py
│   │   ├── test_similarity.py
│   │   ├── test_persistent_homology.py
│   │   └── ...
│   │
│   ├── integration/             # 統合テスト
│   │   ├── test_phase1.py
│   │   ├── test_phase2.py
│   │   ├── test_phase3.py
│   │   └── test_full_pipeline.py
│   │
│   └── fixtures/                # テストデータ
│       ├── sample_papers.json
│       ├── sample_distance_matrix.npy
│       └── known_voids.json
│
├── data/                        # データ（.gitignore対象）
│   │
│   ├── raw/                     # 生データ（OpenAlex取得）
│   │   ├── papers_chi_2021-2026.jsonl
│   │   ├── papers_neurips_2021-2026.jsonl
│   │   └── ...
│   │
│   ├── processed/               # 処理済みデータ
│   │   ├── embeddings/          # 埋め込みベクトル
│   │   │   └── paper_embeddings.npy
│   │   ├── networks/            # ネットワーク
│   │   │   ├── distance_matrix.npy
│   │   │   ├── citation_graph.pkl
│   │   │   └── simplicial_complex.pkl
│   │   └── filtrations/         # フィルトレーション結果
│   │       └── vietoris_rips_filtration.pkl
│   │
│   ├── metadata/                # メタデータ
│   │   ├── source_ids.json      # Source IDマッピング
│   │   ├── venue_mapping.json   # カンファレンス情報
│   │   └── paper_index.json     # 論文インデックス
│   │
│   └── cache/                   # キャッシュ
│       └── openalex/            # OpenAlex APIキャッシュ
│
├── results/                     # 分析結果（.gitignore対象）
│   │
│   ├── persistence_diagrams/    # Persistence Diagram可視化
│   │   ├── h0_persistence_diagram.png
│   │   ├── h1_persistence_diagram.png
│   │   ├── h2_persistence_diagram.png
│   │   └── barcodes/            # バーコード可視化
│   │
│   ├── voids/                   # Void検出結果
│   │   ├── top_k_voids.json
│   │   ├── void_boundaries.json
│   │   └── void_visualizations/ # Void可視化
│   │
│   └── networks/                # ネットワーク可視化
│       ├── similarity_network.png
│       └── citation_network.png
│
├── reports/                     # 生成レポート
│   ├── void_analysis_report.md
│   ├── recommendations.json
│   ├── hypothetical_papers.json
│   └── validation/              # 検証レポート
│       ├── phase1_validation.md
│       ├── phase2_validation.md
│       └── phase3_validation.md
│
├── scripts/                     # 実行スクリプト
│   ├── run_phase1.py            # Phase 1実行
│   ├── run_phase2.py            # Phase 2実行
│   ├── run_phase3.py            # Phase 3実行
│   ├── run_full_pipeline.py     # 全パイプライン実行
│   └── validate_results.py      # 結果検証
│
├── notebooks/                   # Jupyter Notebooks（探索的分析用）
│   ├── 01_explore_data.ipynb
│   ├── 02_explore_embeddings.ipynb
│   ├── 03_explore_voids.ipynb
│   └── 99_validation.ipynb
│
└── docs/                        # ドキュメント
    ├── api_reference.md         # APIリファレンス
    ├── theory.md                # 理論的背景
    └── troubleshooting.md       # トラブルシューティング
```

## ディレクトリ説明

### `config/`
設定ファイル群。YAML形式で管理し、実装パラメータを変更しやすくする。

### `src/`
実装コード。フェーズ別に分割しており、各フェーズは独立してテスト・実行可能。

### `tests/`
テストコード。ユニットテストと統合テストを分離。

### `data/`
データファイル。`.gitignore`に追加してGit管理から除外（大容量のため）。

### `results/`
分析結果。可視化画像やJSON形式の結果ファイル。

### `reports/`
生成レポート。Markdown形式の分析レポートとJSON形式の構造化データ。

### `scripts/`
実行スクリプト。各フェーズまたは全パイプラインを実行。

### `notebooks/`
Jupyter Notebooks。探索的分析やデバッグ用。

## ファイル命名規則

### Pythonモジュール
- `snake_case.py` - ファイル名
- `PascalCase` - クラス名
- `snake_case` - 関数・変数名

### データファイル
- `papers_{venue}_{year_range}.jsonl` - 論文データ
- `{metric}_matrix.npy` - 数値行列
- `{entity}_{id}.json` - エンティティ情報

### 結果ファイル
- `{phase}_{step}_{description}.{ext}` - 分析結果
- `report_{date}.md` - レポート

## 依存関係管理

### 環境変数
`.env`ファイルで管理:
```
GEMINI_API_KEY=your-key
OPENALEX_EMAIL=your-email@example.com
DATA_DIR=./data
RESULTS_DIR=./results
```

### 設定ファイル
`config/`配下のYAMLファイルで実装パラメータを管理。






