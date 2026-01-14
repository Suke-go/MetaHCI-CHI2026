# Revised Evaluation Scripts (査読対応版)

このディレクトリには、査読コメントに対応した追加実験と検証のスクリプトが含まれています。

## 対応した査読コメント

### A1. 強いベースラインを3つ追加 ✅

1. **Semantic Similarity × Under-cooccurrence**
   - `baseline_semantic_under_cooccurrence()`
   - Score = cos(i,j) × (1 / (1 + coocCount))
   - "似てるのにまだ結びついてない"ペアを上位にする

2. **Triangle Deficit / Edge Embeddedness**
   - `baseline_triangle_deficit()`
   - 共通近傍数、Jaccard係数、エッジクラスタリング係数を計算
   - "橋"っぽいエッジ（三角が埋まりにくい）を検出

3. **Link Prediction系（Adamic-Adar / Resource Allocation）**
   - `baseline_link_prediction()`
   - AAスコアとRAスコアを組み合わせ
   - ネットワークで"将来つながりそう"を予測

### A2. Community定義を1つに固定 ✅

- `get_louvain_communities()`: Louvainアルゴリズムで固定
- ブリッジ判定は `comm(u) != comm(v)` のみ（connected componentsは使わない）

### A3. ε_sepの決め方をデータ駆動にする ✅

- `find_data_driven_epsilon_sep()`: 最大連結成分サイズの急増点の直前を自動決定
- しきい値は最大成分が全ノードの30%を超える直前

### A4. 統計を非パラメトリック＋CIに変更 ✅

- `run_multi_window_evaluation()`: 9 windows（2010-2018）で評価
- Bootstrap信頼区間（1000回）
- 置換検定（permutation test）でH1 vs ベースラインを比較

### A5. "統合"定義を2段階にする ✅

- Raw: coocCount ≥ 5（従来）
- IDF補正: coocCount ≥ 5 AND 両方が一般語ではない
- `evaluate_integration()`: 両方の結果を返す

### A6. ケーススタディを時系列図付きで作成 ✅

- `case_study_timeline.py`: VR-Therapy等の成功例の時系列可視化
- 検出年、共起回数の推移、代表論文を含む報告書を生成

## ファイル構成

```
TDA/CTS/
├── scripts/
│   ├── revised_baseline_comparison.py  # メインの評価スクリプト（A1-A5対応）
│   └── case_study_timeline.py          # ケーススタディ可視化（A6対応）
└── results/
    ├── revised_evaluation/              # 評価結果
    └── case_studies/                    # ケーススタディ結果
```

## 実行方法

### 1. 複数ウィンドウ評価（推奨）

```bash
cd TDA/CTS
python scripts/revised_baseline_comparison.py
```

デフォルトで2010-2018の9ウィンドウで評価を実行し、以下を出力：
- `results/revised_evaluation/multi_window_evaluation.json`
- 各手法の統合率（Raw + IDF補正）
- Bootstrap信頼区間
- 置換検定のp値

### 2. 単一ウィンドウ評価

```bash
python scripts/revised_baseline_comparison.py --single \
    --base-year 2012 --future-year 2018 --top-n 50
```

### 3. ケーススタディ（VR-Therapy例）

```bash
python scripts/case_study_timeline.py
```

以下を生成：
- `results/case_studies/timeline_vr_therapy_2013.png`
- `results/case_studies/report_vr_therapy_2013.json`

## 出力形式

### multi_window_evaluation.json

```json
{
  "window_results": [...],
  "aggregated": {
    "h1_bridges": {
      "integrated_raw": {
        "mean": 37.5,
        "std": 13.7,
        "ci_lower": 28.2,
        "ci_upper": 46.8,
        "values": [35.0, 40.0, 38.0, ...]
      },
      "integrated_idf": {
        "mean": 32.1,
        "std": 12.3,
        "ci_lower": 24.5,
        "ci_upper": 39.7,
        "values": [30.0, 35.0, 32.0, ...]
      }
    },
    "semantic_under_cooc": {
      ...
      "permutation_test_vs_h1": {
        "p_value": 0.001,
        "observed_diff": 15.2
      }
    }
  },
  "n_windows": 9
}
```

### case_study_report.json

```json
{
  "word1": "vr",
  "word2": "therapy",
  "detection_year": 2013,
  "cooccurrence": {
    "at_detection": 0,
    "at_end": 12,
    "by_year": {
      "2010": 0,
      "2011": 0,
      ...
    }
  },
  "cycle": ["vr", "therapy"],
  "timeline_plot": "results/case_studies/timeline_vr_therapy_2013.png",
  "lead_time": 3,
  "integrated": true
}
```

## 主要な変更点

### 1. ベースライン比較（A1）

- 既存: Louvain Cross-Edges, Edge Betweenness（2つ）
- 追加: Semantic×Under-cooccurrence, Triangle Deficit, Link Prediction（3つ）
- **合計6手法**で比較

### 2. コミュニティ定義（A2）

- 固定: Louvainアルゴリズムのみ
- ε_sepでのグラフ構築 → Louvainでクラスタ割当
- ブリッジ判定: `comm(u) != comm(v)` のみ

### 3. ε_sep決定（A3）

- データ駆動: 最大連結成分サイズの急増点の直前
- 手動設定から自動決定へ

### 4. 統計手法（A4）

- 非パラメトリック: Bootstrap CI, 置換検定
- ウィンドウ数: 4 → 9（2010-2018）
- t検定から卒業

### 5. 統合定義（A5）

- 2段階: Raw（従来） + IDF補正
- IDF補正: 両方が一般語（低IDF）のペアを除外

### 6. ケーススタディ（A6）

- 時系列図: 年ごとの共起回数の推移
- 証拠ベース: 数字入りの報告書

## 注意事項

1. **実行時間**: 複数ウィンドウ評価は数時間かかる場合があります
2. **メモリ**: 大規模な語彙セット（>500語）ではメモリ使用量に注意
3. **依存関係**: gudhi, python-louvain, networkx, scipy, numpy, matplotlib が必要

## 次のステップ

1. スクリプトを実行して結果を確認
2. 結果を論文に反映（Table、Figure）
3. 必要に応じてパラメータ調整（top_n, integration_threshold等）

## トラブルシューティング

### gudhiが見つからない
```bash
pip install gudhi
```

### python-louvainが見つからない
```bash
pip install python-louvain
```

### メモリエラー
- `top_n`を減らす（例: 50 → 30）
- 語彙サイズを制限（既に500語に制限済み）




