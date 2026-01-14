# Topological Void Scouting 実装計画書

## 概要

本ドキュメントは、「位相的空隙の探索：OpenAlexと永続的ホモロジーを用いたHCI学際的収束予測」レポートに基づく実装計画です。

## 実装フェーズ

### Phase 0: 基盤整備 ✅ (完了)

- [x] OpenAlex API連携コード (`openalex/fetch_paper_data.py`)
- [x] 埋め込み計算インフラ (`embeddings/compute_embeddings.py`)
- [x] 類似度・距離計算 (`embeddings/similarity.py`)
- [x] ユーティリティ (`utils/env.py`)

### Phase 1: Advanced Data Harvesting (データ収集)

**目標**: OpenAlexから多カンファレンス論文データを取得

#### Step 1.1: Source ID Resolution
- [ ] `/sources`エンドポイントでのカンファレンス検索実装
- [ ] Source IDマッピングテーブルの生成・キャッシュ
- [ ] 同名ジャーナルの排除ロジック

#### Step 1.2: Filter-Based Retrieval
- [ ] Source IDリストによる`/works`フィルタリング
- [ ] 大規模データ取得のバッチ処理
- [ ] 進捗管理と再開機能

#### Step 1.3: Text Reconstruction
- [x] `abstract_inverted_index`復元 (`rebuild_openalex_abstract`)
- [ ] 復元品質の検証
- [ ] エラーハンドリング強化

**検証**:
- 各カンファレンスから期待される件数が取得できるか
- アブストラクト復元の精度（サンプル検証）

**成果物**:
- `data/raw/papers_*.jsonl` (年別・カンファレンス別)
- `data/metadata/source_ids.json` (Source IDマッピング)

### Phase 2: Network Modeling & Simplicial Complex Construction

**目標**: 論文ネットワークを位相的構造（単体複体）に変換

#### Step 2.1: Semantic Similarity Network
- [x] 埋め込み計算 (`embeddings/compute_embeddings.py`)
- [x] コサイン類似度行列計算 (`embeddings/similarity.py`)
- [ ] 類似度→距離変換の最適化
- [ ] 距離行列のキャッシュ機能

#### Step 2.2: Citation Scaffold Construction
- [ ] 引用ネットワーク構築
- [ ] 分野外引用への重み付け
- [ ] 引用ネットワークと意味ネットワークの統合

#### Step 2.3: Vietoris-Rips Complex Filtration
- [ ] GUDHIまたはRipserライブラリの導入
- [ ] 距離閾値$\epsilon$によるフィルトレーション実装
- [ ] 単体複体（Simplicial Complex）の構築
- [ ] フィルトレーションパラメータの最適化

**検証**:
- 距離行列の対称性・非負性
- 単体複体の基本統計（ノード数、エッジ数、三角形数など）
- フィルトレーションの進行確認

**成果物**:
- `data/processed/distance_matrix.npy`
- `data/processed/filtration_data.pkl`
- `data/processed/simplicial_complex.pkl`

### Phase 3: Void Detection & Persistence Analysis

**目標**: 高次元Void ($H_2$) の検出と意味的解釈

#### Step 3.1: Persistent Homology Calculation
- [ ] GUDHI/Ripserによる永続的ホモロジー計算
- [ ] $H_0$, $H_1$, $H_2$の計算
- [ ] Persistence Diagram (PD) の生成
- [ ] バーコード（Barcode）の可視化

#### Step 3.2: Filtering for Significance
- [ ] Persistence = (Death - Birth) の計算
- [ ] 持続性閾値によるフィルタリング
- [ ] Top-K Void抽出
- [ ] ノイズ除去の統計的検証

#### Step 3.3: Boundary Analysis (Void Localization)
- [ ] Void境界（Boundary）の特定
- [ ] 境界を構成する論文（Generators）の抽出
- [ ] 論文メタデータ（Venue, Topics, Keywords）の分析
- [ ] Void座標の可視化

**検証**:
- Persistence Diagramの妥当性（既知のVoidが検出されるか）
- 境界論文の妥当性（人間による定性評価）
- $H_2$ Voidの統計的検証

**成果物**:
- `results/persistence_diagrams/h0_pd.png`
- `results/persistence_diagrams/h1_pd.png`
- `results/persistence_diagrams/h2_pd.png`
- `results/voids/top_k_voids.json`
- `results/voids/void_boundaries.json`

### Phase 4: Insight Generation & Reporting

**目標**: Voidから研究機会を予測・レポート生成

#### Step 4.1: Convergence Prediction
- [ ] Voidを埋める「仮想論文」の構想生成
- [ ] 推奨カンファレンスの特定
- [ ] 組み合わせるべきTopicsの抽出

#### Step 4.2: Recommendations
- [ ] カンファレンスペアの推奨
- [ ] 境界論文リストの生成
- [ ] 統合レポートの自動生成

**検証**:
- 生成された推奨事項の妥当性（ドメイン専門家による評価）
- 過去の融合事例との整合性

**成果物**:
- `reports/void_analysis_report.md`
- `reports/recommendations.json`
- `reports/hypothetical_papers.json`

## 実装優先順位

### Priority 1 (MVP: Minimum Viable Product)
1. Phase 1: データ収集（CHI, NeurIPSの2カンファレンスから開始）
2. Phase 2.1: 意味的距離行列の構築
3. Phase 2.3: Vietoris-Rips複体構築
4. Phase 3.1: 永続的ホモロジー計算（$H_2$）
5. Phase 3.2: Top-K Void抽出

### Priority 2 (拡張)
1. Phase 1: 全カンファレンス対応
2. Phase 2.2: 引用ネットワーク統合
3. Phase 3.3: Void境界分析
4. Phase 4: インサイト生成

### Priority 3 (最適化・検証)
1. パフォーマンス最適化
2. 統計的検証の強化
3. 可視化の改善
4. ドキュメント整備

## 技術スタック

### 必須ライブラリ
- `gudhi` または `ripser` - 永続的ホモロジー計算
- `numpy`, `scipy` - 数値計算
- `requests` - OpenAlex API
- `google-generativeai` - 埋め込み計算

### 推奨ライブラリ
- `networkx` - ネットワーク可視化
- `matplotlib`, `plotly` - Persistence Diagram可視化
- `pandas` - データ分析
- `tqdm` - 進捗表示

## 検証戦略

### ユニットテスト
- 各関数・モジュールの単体テスト
- エッジケースの検証

### 統合テスト
- エンドツーエンドのパイプラインテスト
- 小規模データセットでの動作確認

### 検証データセット
- 既知のVoidを持つ合成データセット
- 過去の融合事例を含む実データサブセット

### 検証レポート
- 各フェーズの実行結果と統計
- 検証結果のサマリー






