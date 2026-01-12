"""
Route C: Auditable Atlas - Main Execution Script

Generates 5 Claim Cards for CHI 2026 submission.
Each card includes:
- Generator concepts (domain-specific keyphrases)
- Witness papers
- Bootstrap stability
- Matched-null significance
- Counterfactual evidence (2010-2015 baseline)
"""

import argparse
import json
import logging
from pathlib import Path
from datetime import datetime

from cluster_definitions import (
    CLUSTER_FILTERS,
    filter_papers_by_cluster,
    load_year_corpus
)
from generate_claim_cards import (
    build_concept_graph,
    compute_graph_ph,
    extract_generator_with_witnesses,
    compute_generator_stability,
    compute_matched_null_significance,
    print_claim_card
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def generate_cluster_claim_card(
    papers: list,
    cluster_name: str,
    year: int,
    n_bootstrap: int = 50
) -> dict:
    """
    Generate a claim card for a specific cluster.
    
    Args:
        papers: List of papers (already filtered for cluster)
        cluster_name: Cluster identifier
        year: Year of analysis
        n_bootstrap: Number of bootstrap samples for stability
        
    Returns:
        Claim card dict or None
    """
    if len(papers) < 50:
        logger.warning(f"Insufficient papers for {cluster_name}: {len(papers)}")
        return None
    
    logger.info(f"Building concept graph for {cluster_name} ({len(papers)} papers)")
    
    # Build concept graph
    G = build_concept_graph(papers)
    
    if G.number_of_edges() < 10:
        logger.warning(f"Insufficient edges for {cluster_name}: {G.number_of_edges()}")
        return None
    
    # Compute persistent homology
    result = compute_graph_ph(G)
    if not result or not result[0]:
        logger.warning(f"No H1 features for {cluster_name}")
        return None
    
    h1_features, G, nodes, node_idx, dist_matrix = result
    
    logger.info(f"Found {len(h1_features)} H1 features for {cluster_name}")
    
    # Extract top generator
    top_generator = None
    for i, feat in enumerate(h1_features[:15]):
        gen = extract_generator_with_witnesses(G, feat, dist_matrix, nodes, node_idx)
        if gen and len(gen["concepts"]) >= 3:
            top_generator = gen
            logger.info(f"  Generator found: {gen['concepts'][:5]}")
            break
    
    if not top_generator:
        logger.warning(f"No valid generator for {cluster_name}")
        return None
    
    # Compute stability
    logger.info(f"Computing bootstrap stability ({n_bootstrap} samples)...")
    stability = compute_generator_stability(papers, top_generator, n_bootstrap)
    
    # Compute matched-null significance
    logger.info("Computing matched-null significance...")
    p_value = compute_matched_null_significance(G, top_generator, n_perms=50)
    
    # Build claim card
    cluster_info = CLUSTER_FILTERS.get(cluster_name, {})
    
    return {
        "cluster": cluster_name,
        "cluster_description": cluster_info.get("description", cluster_name),
        "year": year,
        "paper_count": len(papers),
        "generator_concepts": top_generator["concepts"],
        "witness_papers": top_generator["witness_papers"],
        "persistence": top_generator["persistence"],
        "stability": stability,
        "matched_null_p": p_value,
        "generated_at": datetime.now().isoformat()
    }


def add_counterfactual(
    claim_card: dict,
    corpus_dir: Path,
    cluster_name: str,
    baseline_years: list = [2010, 2011, 2012, 2013, 2014, 2015]
) -> dict:
    """
    Add counterfactual evidence by checking if generator exists in baseline years.
    
    Args:
        claim_card: Existing claim card
        corpus_dir: Path to corpus directory
        cluster_name: Cluster identifier
        baseline_years: Years to use as baseline
        
    Returns:
        Updated claim card with counterfactual evidence
    """
    if not claim_card:
        return claim_card
    
    target_concepts = set(claim_card["generator_concepts"][:5])  # Use top 5 concepts
    
    # Load and combine baseline papers
    baseline_papers = []
    for year in baseline_years:
        year_papers = load_year_corpus(corpus_dir, year)
        baseline_papers.extend(filter_papers_by_cluster(year_papers, cluster_name))
    
    if len(baseline_papers) < 20:
        claim_card["counterfactual"] = {
            "baseline_years": baseline_years,
            "baseline_paper_count": len(baseline_papers),
            "status": "insufficient_data",
            "generator_present": None
        }
        return claim_card
    
    logger.info(f"Checking counterfactual: {len(baseline_papers)} papers from {baseline_years[0]}-{baseline_years[-1]}")
    
    # Build baseline graph and check for generator concepts
    G = build_concept_graph(baseline_papers)
    present_nodes = set(G.nodes())
    
    overlap = target_concepts & present_nodes
    overlap_ratio = len(overlap) / len(target_concepts) if target_concepts else 0
    
    claim_card["counterfactual"] = {
        "baseline_years": baseline_years,
        "baseline_paper_count": len(baseline_papers),
        "generator_present": overlap_ratio > 0.6,  # >60% overlap = present
        "overlap_ratio": overlap_ratio,
        "concepts_found": list(overlap),
        "concepts_missing": list(target_concepts - present_nodes)
    }
    
    return claim_card


def generate_explanation(claim_card: dict) -> str:
    """Generate a 2-sentence explanation for an HCI researcher."""
    if not claim_card:
        return ""
    
    concepts = claim_card["generator_concepts"][:4]
    cluster_desc = claim_card.get("cluster_description", claim_card["cluster"])
    counterfactual = claim_card.get("counterfactual", {})
    
    # First sentence: what the generator is
    concept_str = " ↔ ".join(concepts)
    sentence1 = f"In {cluster_desc} ({claim_card['year']}), we detect a robust topological cycle connecting [{concept_str}]."
    
    # Second sentence: what it means
    if counterfactual.get("generator_present"):
        sentence2 = f"This structure was already present in 2010-2015, indicating a stable research theme."
    else:
        sentence2 = f"This structure was absent in the 2010-2015 baseline, suggesting an emerging connection."
    
    return f"{sentence1} {sentence2}"


def run_route_c(
    corpus_dir: Path,
    output_dir: Path,
    target_year: int = 2024,
    clusters: list = None,
    n_bootstrap: int = 50,
    skip_counterfactual: bool = False
):
    """
    Run the full Route C pipeline.
    
    Args:
        corpus_dir: Path to yearly JSONL corpus
        output_dir: Output directory for claim cards
        target_year: Year to analyze
        clusters: List of cluster names (or None for all)
        n_bootstrap: Number of bootstrap samples
        skip_counterfactual: Skip counterfactual analysis
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load target year papers
    papers = load_year_corpus(corpus_dir, target_year)
    logger.info(f"Loaded {len(papers)} papers from {target_year}")
    
    if not papers:
        logger.error(f"No papers found for {target_year}")
        return
    
    # Determine clusters to process
    if clusters is None:
        clusters = list(CLUSTER_FILTERS.keys())
    
    all_cards = []
    
    for cluster_name in clusters:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing cluster: {cluster_name}")
        logger.info(f"{'='*60}")
        
        # Filter papers
        cluster_papers = filter_papers_by_cluster(papers, cluster_name)
        logger.info(f"Filtered to {len(cluster_papers)} papers for {cluster_name}")
        
        # Generate claim card
        card = generate_cluster_claim_card(
            cluster_papers, cluster_name, target_year, n_bootstrap
        )
        
        if card:
            # Add counterfactual
            if not skip_counterfactual:
                card = add_counterfactual(card, corpus_dir, cluster_name)
            
            # Add explanation
            card["explanation"] = generate_explanation(card)
            
            # Print card
            print_claim_card(card)
            
            # Save individual card
            card_path = output_dir / f"{cluster_name}_{target_year}.json"
            with open(card_path, "w", encoding="utf-8") as f:
                json.dump(card, f, indent=2)
            logger.info(f"Saved claim card to {card_path}")
            
            all_cards.append(card)
        else:
            logger.warning(f"Failed to generate card for {cluster_name}")
    
    # Generate summary
    if all_cards:
        summary_path = output_dir / "claim_cards_summary.md"
        generate_summary_markdown(all_cards, summary_path, target_year)
        logger.info(f"Saved summary to {summary_path}")
    
    return all_cards


def generate_summary_markdown(cards: list, output_path: Path, year: int):
    """Generate a summary markdown file for all claim cards."""
    lines = [
        f"# Route C: Auditable Atlas - Claim Cards Summary ({year})",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "---",
        ""
    ]
    
    for card in cards:
        lines.extend([
            f"## {card.get('cluster_description', card['cluster'])}",
            "",
            f"**Cluster:** `{card['cluster']}`",
            f"**Papers analyzed:** {card['paper_count']}",
            "",
            "### Generator Cycle",
            "",
            f"**Concepts:** {' ↔ '.join(card['generator_concepts'])}",
            "",
            "### Metrics",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Persistence | {card['persistence']:.3f} |",
            f"| Stability | {card['stability']:.2f} |",
            f"| Matched-Null p | {card['matched_null_p']:.3f} |",
            ""
        ])
        
        # Counterfactual
        cf = card.get("counterfactual", {})
        if cf:
            status = "Present ✓" if cf.get("generator_present") else "Absent ✗"
            lines.extend([
                "### Counterfactual (2010-2015)",
                "",
                f"**Generator in baseline:** {status}",
                f"**Overlap ratio:** {cf.get('overlap_ratio', 0):.1%}",
                ""
            ])
        
        # Witness papers
        lines.extend([
            "### Witness Papers",
            ""
        ])
        for p in card.get("witness_papers", [])[:5]:
            lines.append(f"- {p}")
        
        lines.extend([
            "",
            f"**Explanation:** {card.get('explanation', '')}",
            "",
            "---",
            ""
        ])
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Route C: Auditable Atlas")
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/by_year"),
                       help="Path to corpus directory")
    parser.add_argument("--output", type=Path, default=Path("results/claim_cards"),
                       help="Output directory")
    parser.add_argument("--year", type=int, default=2024,
                       help="Target year")
    parser.add_argument("--cluster", type=str, default=None,
                       help="Single cluster to process (or all if not specified)")
    parser.add_argument("--bootstrap", type=int, default=50,
                       help="Number of bootstrap samples")
    parser.add_argument("--skip-counterfactual", action="store_true",
                       help="Skip counterfactual analysis")
    parser.add_argument("--dry-run", action="store_true",
                       help="Just print cluster stats without generating cards")
    
    args = parser.parse_args()
    
    if args.dry_run:
        from cluster_definitions import get_cluster_stats
        papers = load_year_corpus(args.corpus, args.year)
        stats = get_cluster_stats(papers)
        print(f"\nCluster Coverage for {args.year}:")
        print("-" * 50)
        for name, info in stats.items():
            print(f"{info['description']:30s}: {info['paper_count']:4d} papers ({info['percentage']:.1f}%)")
        return
    
    clusters = [args.cluster] if args.cluster else None
    
    run_route_c(
        corpus_dir=args.corpus,
        output_dir=args.output,
        target_year=args.year,
        clusters=clusters,
        n_bootstrap=args.bootstrap,
        skip_counterfactual=args.skip_counterfactual
    )


if __name__ == "__main__":
    main()
