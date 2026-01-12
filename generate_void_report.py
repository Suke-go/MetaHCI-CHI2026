"""Comprehensive TDA Void Analysis Report Generator.

Analyzes void boundaries across all years and generates a detailed report.
"""
import json
import sys
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

# Fix Windows console encoding
sys.stdout.reconfigure(encoding='utf-8')


def load_boundaries(year: int) -> list:
    """Load void boundaries for a specific year."""
    path = Path(f"results/experiments/fullpapers/{year}/voids/void_boundaries.json")
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("boundaries", [])


def load_top_k_voids(year: int) -> list:
    """Load top-k voids for a specific year."""
    path = Path(f"results/experiments/fullpapers/{year}/voids/top_k_voids.json")
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("voids", [])


def analyze_year(year: int) -> dict:
    """Analyze voids for a specific year."""
    boundaries = load_boundaries(year)
    top_k = load_top_k_voids(year)
    
    if not boundaries:
        return None
    
    # Collect all unique boundary papers
    all_papers = {}
    paper_void_count = Counter()  # How many voids each paper appears in
    
    for item in boundaries:
        for paper in item.get("boundary_papers", []):
            paper_id = paper.get("id") or paper.get("doi")
            if paper_id:
                all_papers[paper_id] = paper
                paper_void_count[paper_id] += 1
    
    # Find papers that appear in multiple voids (key boundary papers)
    key_papers = [(pid, count) for pid, count in paper_void_count.items() if count >= 5]
    key_papers.sort(key=lambda x: -x[1])
    
    # Venue distribution
    venue_counts = Counter(p.get("venue", "unknown") for p in all_papers.values())
    
    return {
        "year": year,
        "num_voids": len(boundaries),
        "total_unique_papers": len(all_papers),
        "venue_distribution": dict(venue_counts),
        "key_boundary_papers": [
            {
                "id": pid,
                "void_count": count,
                "title": all_papers[pid].get("title", "Unknown"),
                "venue": all_papers[pid].get("venue", "unknown"),
            }
            for pid, count in key_papers[:20]
        ],
        "all_papers": all_papers,
        "boundaries": boundaries,
    }


def generate_report() -> str:
    """Generate comprehensive markdown report."""
    lines = []
    lines.append("# TDA Void Analysis Report")
    lines.append(f"\n**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("\n## 概要 (Overview)")
    lines.append("\nこのレポートは、CHI + UIST (2010-2015) の論文データに対する位相的データ解析（TDA）の結果をまとめたものです。")
    lines.append("永続的ホモロジー H₂ により検出された「Void（空隙）」は、**意味的に近いが研究としてつながっていない領域**を示します。")
    
    # Analyze all years
    years = [2010, 2011, 2012, 2013, 2014, 2015]
    all_analyses = {}
    
    lines.append("\n## 年別サマリー (Yearly Summary)")
    lines.append("\n| 年 | Void数 | ユニーク論文数 | CHI | UIST |")
    lines.append("|---:|-------:|-------------:|----:|-----:|")
    
    for year in years:
        analysis = analyze_year(year)
        if analysis:
            all_analyses[year] = analysis
            chi = analysis["venue_distribution"].get("chi", 0)
            uist = analysis["venue_distribution"].get("uist", 0)
            lines.append(f"| {year} | {analysis['num_voids']} | {analysis['total_unique_papers']} | {chi} | {uist} |")
    
    # Key boundary papers across all years
    lines.append("\n## 重要な境界論文 (Key Boundary Papers)")
    lines.append("\n複数のVoidに繰り返し出現する論文は、研究領域の「端」にあり、未開拓領域への入り口となる可能性があります。")
    
    for year in years:
        if year not in all_analyses:
            continue
        analysis = all_analyses[year]
        
        lines.append(f"\n### {year}年")
        lines.append("\n| 出現回数 | 会議 | 論文タイトル |")
        lines.append("|--------:|:----:|:------------|")
        
        for paper in analysis["key_boundary_papers"][:10]:
            venue = paper["venue"].upper()
            title = paper["title"][:80] + "..." if len(paper["title"]) > 80 else paper["title"]
            lines.append(f"| {paper['void_count']} | {venue} | {title} |")
    
    # Detailed void analysis for the latest year
    lines.append("\n## 2015年 Void詳細分析")
    
    if 2015 in all_analyses:
        analysis = all_analyses[2015]
        
        for i, item in enumerate(analysis["boundaries"][:5], 1):
            void_info = item.get("void", {})
            papers = item.get("boundary_papers", [])
            
            lines.append(f"\n### Void {i}")
            lines.append(f"\n- **Birth (ε)**: {void_info.get('birth', 'N/A'):.4f}")
            lines.append(f"- **Persistence**: ∞ (永続)")
            lines.append(f"- **境界論文数**: {len(papers)}")
            
            # Categorize papers by theme (simple keyword matching)
            themes = defaultdict(list)
            for p in papers:
                title = p.get("title", "").lower()
                if "touch" in title or "gesture" in title:
                    themes["タッチ/ジェスチャー"].append(p)
                elif "mobile" in title or "phone" in title:
                    themes["モバイル"].append(p)
                elif "wearable" in title or "head" in title:
                    themes["ウェアラブル/HMD"].append(p)
                elif "speech" in title or "voice" in title or "conversation" in title:
                    themes["音声/会話"].append(p)
                elif "memory" in title or "reminisce" in title:
                    themes["記憶/回想"].append(p)
                elif "art" in title or "design" in title or "creative" in title:
                    themes["アート/デザイン"].append(p)
                elif "accessibility" in title or "impair" in title:
                    themes["アクセシビリティ"].append(p)
                elif "display" in title or "screen" in title or "wall" in title:
                    themes["ディスプレイ"].append(p)
                else:
                    themes["その他"].append(p)
            
            lines.append("\n**テーマ別分布**:")
            for theme, theme_papers in sorted(themes.items(), key=lambda x: -len(x[1])):
                if theme != "その他" and len(theme_papers) > 0:
                    lines.append(f"- {theme}: {len(theme_papers)}件")
            
            lines.append("\n**代表的な境界論文**:")
            for p in papers[:5]:
                venue = p.get("venue", "unknown").upper()
                title = p.get("title", "Unknown")
                lines.append(f"- [{venue}] {title}")
    
    # Research opportunity suggestions
    lines.append("\n## 未開拓研究領域の示唆")
    lines.append("\n境界論文のテーマ組み合わせから、以下の研究方向が示唆されます：")
    lines.append("""
1. **クロスデバイス × 参加型アート**
   - 複数デバイス間でのアート体験記録・共有
   - 分散型アクティビティのドキュメンテーション

2. **ウェアラブル × 記憶・回想デザイン**
   - ウェアラブルセンサーを使った記憶トリガー検出
   - ライフログからの回想支援システム

3. **音声UI × アクセシビリティ × VR/AR**
   - 運動障害ユーザー向け音声駆動VR制御
   - ハンズフリーHMD操作の新手法

4. **タッチ人間工学 × 隠れたコンピューティング**
   - 無意識のタッチ入力パターン活用
   - Calm Computing的タッチインターフェース

5. **会話インターフェース × デバイス連携**
   - 音声による複数デバイス同時制御
   - 連続音声ストリームのマルチデバイス活用
""")
    
    lines.append("\n## メソドロジー")
    lines.append("""
- **データソース**: CHI + UIST (2010-2015) のフルペーパー
- **距離指標**: 論文埋め込みのコサイン距離
- **TDA手法**: Vietoris-Rips複体 + 永続的ホモロジー (GUDHI)
- **検出対象**: H₂ (2次元の空洞 = Void)
- **Persistence = ∞**: 最大距離まで埋まらない永続的空隙
""")
    
    return "\n".join(lines)


def main():
    report = generate_report()
    
    # Save report
    output_path = Path("results/tda_void_analysis_report.md")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    
    print(report)
    print(f"\n\n=== Report saved to: {output_path} ===")


if __name__ == "__main__":
    main()
