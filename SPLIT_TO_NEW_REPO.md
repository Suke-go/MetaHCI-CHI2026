## CHI/TDA を別リポジトリに切り出す手順（Windows / Git Subtree）

このリポジトリ（`WISSpectrrum.github.io`）は Web/汎用処理も含んでいるため、研究用の `TDA/` は **別リポジトリ**に分離するのが安全です。

ここでは **履歴を保ったまま** `TDA/` ディレクトリだけを新リポジトリに切り出す、最も依存が少ない方法として `git subtree split` を使います。

### 0) 前提

- 元リポジトリのルート（この repo）で実行する
- 変更がある場合は、必要に応じてコミットしてから実行する（未コミットでも可能だが事故りやすい）

### 1) `TDA/` だけの履歴ブランチを作る

```bash
git subtree split --prefix TDA -b split/tda
```

### 2) 新しいローカルリポジトリを作って取り込む

（例：親ディレクトリに `chi-tda` という新 repo を作る）

```bash
cd ..
mkdir chi-tda
cd chi-tda
git init
git pull ..\WISSpectrrum.github.io split/tda
```

### 3) GitHub 側に新リポジトリを作って push

```bash
git remote add origin <新リポジトリのURL>
git push -u origin main
```

### 4) 元リポジトリ側は（任意）で `TDA/` を削除

元 repo から `TDA/` を消す場合は、切り出しが完了してから行ってください。

```bash
git rm -r TDA
git commit -m "Remove TDA subtree (moved to separate repo)"
```

---

### 補足: `TDA/CTS`（CHI原稿）だけを切り出す場合

```bash
git subtree split --prefix TDA/CTS -b split/tda-cts
```

