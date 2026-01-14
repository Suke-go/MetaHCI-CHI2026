## Scripts (entry points & utilities)

この `scripts/` は探索・検証・図版生成が混在しやすいので、最低限「何を使えばよいか」をここにまとめます。

### よく使う（入口）

- `generate_teaser_panels.py`
  - CHI teaser のパネル（A–F）を `../figures/teaser_panels/` に生成
- `generate_result_figures_light.py`
  - 論文/スライド向けの軽量な図版セットを生成（主に `../figures/`）
- `generate_priorityA_figures.py`, `generate_intuitive_figures.py`
  - 追加図版（直感図・優先図）を生成

### 検証・主張チェック

- `verify_chi_ea_claims.py`
  - 原稿中の主要な数値/主張を再計算して検算
- `check_results.py`
  - `results/` の整合（欠損や想定ファイルの存在確認）

### 分析（探索）

このディレクトリには多数の分析スクリプトがあります（cluster/trajectory/prediction 等）。
基本は「再現用に残すが、常用入口は上の項目」に寄せる方針です。

