
import argparse
import json
import logging
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class ReportTier(Enum):
    TIER_1_FORENSIC = "Tier 1 (Forensic)"
    TIER_2_SUGGESTIVE = "Tier 2 (Suggestive)"
    DROPPED = "Dropped"
    EMPTY = "Empty"

def classify_topic(topic_data: Dict[str, Any]) -> ReportTier:
    """Classify a topic based on stability and loop properties."""
    
    # Check if we have a representative loop
    loop_info = topic_data.get("representative_loop")
    if not loop_info:
        return ReportTier.EMPTY
    
    # Check H1 Gap Stability (Jaccard)
    # Note: User specified "Stability" >= 0.3. 
    # bootstrap_stability.py outputs 'gap_stability' -> 'mean_jaccard'
    gap_stability = topic_data.get("gap_stability", {}).get("mean_jaccard", 0.0)
    
    # Check Loop Length
    loop_len = loop_info.get("length", 0)
    valid_length = 4 <= loop_len <= 6
    
    if gap_stability >= 0.3 and valid_length:
        return ReportTier.TIER_1_FORENSIC
    elif gap_stability >= 0.14:
        # Tier 2 allows looser stability, loop length is less strict or strict? 
        # User said "Tier 2... Log only". Implicitly suggestive. 
        # Let's keep length requirement or relax it?
        # "Tier 1... Length 4-6". This implies Tier 2 might fail length check OR stability check.
        # But usually Tier 2 is "promising but not stable enough".
        # Let's assume Tier 1 is STRICT on both. Tier 2 is weaker stability.
        if valid_length:
             return ReportTier.TIER_2_SUGGESTIVE
        return ReportTier.DROPPED # Good stability but weird length? Maybe dropped.
    else:
        return ReportTier.DROPPED

def format_claim_card(topic: str, data: Dict[str, Any]) -> str:
    """Format a Tier 1 topic as a detailed Claim Card."""
    loop = data["representative_loop"]["cycle"]
    loop_str = " -> ".join(loop)
    stability = data["gap_stability"]["mean_jaccard"]
    h1_mean = data["h1_complexity"]["mean"]
    h1_ci = (data["h1_complexity"]["ci_low"], data["h1_complexity"]["ci_high"])
    
    consensus = data["gap_stability"]["consensus_boundary"]
    consensus_str = ", ".join(consensus[:10])
    
    card = [
        f"### 🏆 CLAIM CARD: {topic.upper()}",
        f"> **Core Cycle**: `{loop_str}`",
        f"> **Stability**: `{stability:.3f}` (Forensic Grade)",
        "",
        "**Topological Signature**",
        f"- **H1 Intensity**: `{h1_mean:.3f}` (95% CI: `{h1_ci[0]:.3f}` - `{h1_ci[1]:.3f}`)",
        f"- **Consensus Boundary**: `{consensus_str}`",
        "",
        "**Interpretation**",
        "*(Placeholder: Add 2-sentence semantic interpretation here)*",
        ""
    ]
    return "\n".join(card)

def generate_markdown_report(results: Dict[str, Any], year: int) -> str:
    """Generate a Markdown report for the Atlas."""
    
    lines = [
        f"# Auditable Atlas Report: {year}",
        f"Generated on: {logging.Formatter('%(asctime)s').format(logging.LogRecord('',0,'','',0,0,0))}",
        "",
        "## Summary",
        "| Category | Count | Criteria |",
        "|---|---|---|",
    ]
    
    classified_topics = {
        ReportTier.TIER_1_FORENSIC: [],
        ReportTier.TIER_2_SUGGESTIVE: [],
        ReportTier.DROPPED: [],
        ReportTier.EMPTY: [],
    }
    
    for topic, data in results.items():
        tier = classify_topic(data)
        classified_topics[tier].append((topic, data))
        
    lines.append(f"| {ReportTier.TIER_1_FORENSIC.value} | {len(classified_topics[ReportTier.TIER_1_FORENSIC])} | Stability ≥ 0.3, Length 4-6 |")
    lines.append(f"| {ReportTier.TIER_2_SUGGESTIVE.value} | {len(classified_topics[ReportTier.TIER_2_SUGGESTIVE])} | Stability 0.14-0.3 |")
    lines.append(f"| {ReportTier.DROPPED.value} | {len(classified_topics[ReportTier.DROPPED])} | Stability < 0.14 or Invalid Length |")
    lines.append(f"| {ReportTier.EMPTY.value} | {len(classified_topics[ReportTier.EMPTY])} | No Loop Found |")
    lines.append("")
    
    # Tier 1 Section
    lines.append("## 🏆 Tier 1: Forensic Evidence (Display in Atlas)")
    lines.append("> High stability, clean structure. Proven concepts.")
    lines.append("")
    
    if not classified_topics[ReportTier.TIER_1_FORENSIC]:
        lines.append("_No Forensic grade signals found._")
        lines.append("")
    else:
        for topic, data in classified_topics[ReportTier.TIER_1_FORENSIC]:
            lines.append(format_claim_card(topic, data))

    # Tier 2 Section
    lines.append("## ⚠️ Tier 2: Suggestive Signals (Log Only)")
    lines.append("> Moderate stability. Requires manual verification or more data.")
    lines.append("")
    
    if not classified_topics[ReportTier.TIER_2_SUGGESTIVE]:
        lines.append("_No Suggestive signals found._")
        lines.append("")
    else:
        for topic, data in classified_topics[ReportTier.TIER_2_SUGGESTIVE]:
            loop = data["representative_loop"]["cycle"]
            stability = data["gap_stability"]["mean_jaccard"]
            lines.append(f"### 🔸 {topic}")
            lines.append(f"- **Cycle**: `{' -> '.join(loop)}`")
            lines.append(f"- **Stability**: `{stability:.3f}` (⚠️ Suggestive)")
            lines.append("")
        
    # Dropped Section
    lines.append("## ❌ Dropped / Empty")
    lines.append("> Failed stability checks or no topological structure.")
    lines.append("")
    
    if classified_topics[ReportTier.DROPPED] or classified_topics[ReportTier.EMPTY]:
        lines.append("| Topic | Reason | Stats |")
        lines.append("|---|---|---|")
        for topic, data in classified_topics[ReportTier.DROPPED]:
            stability = data.get("gap_stability", {}).get("mean_jaccard", 0.0)
            lines.append(f"| {topic} | Low Stability / Bad Length | Stab: {stability:.3f} |")
        for topic, data in classified_topics[ReportTier.EMPTY]:
            lines.append(f"| {topic} | No Loop | N/A |")
            
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description="Generate Auditable Atlas Report")
    parser.add_argument("--json", type=Path, required=True, help="Input bootstrap JSON results")
    parser.add_argument("--output", type=Path, default=Path("results/atlas_reports"), help="Output directory")
    args = parser.parse_args()
    
    if not args.json.exists():
        logger.error(f"Input file not found: {args.json}")
        return
        
    with open(args.json, "r", encoding="utf-8") as f:
        results = json.load(f)
        
    year_str = args.json.stem.split("_")[-1] # extract year from bootstrap_stability_2024.json
    try:
        year = int(year_str)
    except ValueError:
        year = 0
        
    report_content = generate_markdown_report(results, year)
    
    args.output.mkdir(parents=True, exist_ok=True)
    out_file = args.output / f"atlas_report_{year}.md"
    
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(report_content)
        
    logger.info(f"Report generated: {out_file}")

if __name__ == "__main__":
    main()
