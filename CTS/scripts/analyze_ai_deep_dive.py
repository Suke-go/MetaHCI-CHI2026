"""
AI Killer Card Deep Dive Analysis.

Extracts detailed statistics for the "AI Killer Card" to prove structural change.
1. Identification of the target generator (LLM <-> Mental Health).
2. Deep stats for nodes/edges in 2024.
3. Comparative stats in 2010-2015 baseline.
4. Witness paper enumeration.
"""

import sys
import logging
import numpy as np
import networkx as nx
from pathlib import Path
from collections import Counter

# Import existing modules
sys.path.append(str(Path(__file__).parent))
from cluster_definitions import filter_papers_by_cluster, load_year_corpus
from generate_claim_cards import (
    build_concept_graph,
    compute_graph_ph,
    extract_generator_with_witnesses,
    compute_generator_stability,
    print_claim_card
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

TARGET_CONCEPTS = {"mental_health", "peer_support", "generative_ai", "llm"}

def get_node_frequency(papers, concept):
    """Count papers containing the concept."""
    count = 0
    from generate_claim_cards import extract_paper_keyphrases
    for p in papers:
        # Note: This re-extracts keywords which is slow but accurate
        # For speed, we might want to cache this, but for <1000 papers it's ok
        text = (p.get("title", "") + " " + p.get("abstract", "")).lower()
        if concept.replace("_", " ") in text:
            count += 1
    return count

def get_edge_stats(papers, c1, c2):
    """Count papers containing both concepts."""
    count = 0
    witnesses = []
    for p in papers:
        text = (p.get("title", "") + " " + p.get("abstract", "")).lower()
        c1_text = c1.replace("_", " ")
        c2_text = c2.replace("_", " ")
        if c1_text in text and c2_text in text:
            count += 1
            witnesses.append(p.get("title", "Unknown"))
    return count, witnesses

def analyze_ai_killer():
    corpus_dir = Path("data/raw/by_year")
    
    # 1. Load 2024 Data
    logger.info("Loading 2024 AI papers...")
    papers_2024 = load_year_corpus(corpus_dir, 2024)
    ai_papers_2024 = filter_papers_by_cluster(papers_2024, "ai_human_ai")
    logger.info(f"AI Papers 2024: {len(ai_papers_2024)}")
    
    # 2. Build Graph & Find Generator
    logger.info("Building 2024 Graph...")
    G_2024 = build_concept_graph(ai_papers_2024)
    
    logger.info("Computing Persistence...")
    result = compute_graph_ph(G_2024)
    if not result:
        logger.error("No PH features found.")
        return

    h1_features, G, nodes, node_idx, dist_matrix = result
    
    # Find best generator (prioritize mental health / LLM overlap)
    best_gen = None
    for feat in h1_features[:20]:
        gen = extract_generator_with_witnesses(G, feat, dist_matrix, nodes, node_idx)
        if not gen: continue
        
        concepts = set(gen["concepts"])
        # Check for overlap with target concepts
        if len(concepts.intersection(TARGET_CONCEPTS)) >= 2:
            best_gen = gen
            break
    
    if not best_gen:
        logger.warning("Target generator not found in top 20 features. Using top feature.")
        # Fallback to top feature if specific target not found
        best_gen = extract_generator_with_witnesses(G, h1_features[0], dist_matrix, nodes, node_idx, max_witnesses=10)

    if not best_gen:
        logger.error("No generator could be extracted.")
        return

    concepts = best_gen["concepts"]
    logger.info(f"\nTARGET GENERATOR FOUND: {concepts}")
    
    # 3. Load Baseline Data (2010-2015)
    logger.info("Loading Baseline AI papers (2010-2015)...")
    baseline_papers = []
    for y in range(2010, 2016):
        ps = load_year_corpus(corpus_dir, y)
        baseline_papers.extend(filter_papers_by_cluster(ps, "ai_human_ai"))
    logger.info(f"Baseline Papers: {len(baseline_papers)}")
    
    # 4. Deep Dive Analysis
    print("\n" + "="*60)
    print("AI 'KILLER CARD' DEEP DIVE REPORT")
    print("="*60 + "\n")
    
    print(f"Generator Cycle: {' <-> '.join(concepts)}")
    print(f"Persistence (2024): {best_gen['persistence']:.3f}")
    
    print("\n--- NODE STATISTICS ---")
    print(f"{'Concept':<30} | {'2024 Freq':<10} | {'Base Freq':<10} | {'Growth Rate':<10}")
    print("-" * 70)
    
    for c in concepts:
        freq_2024 = get_node_frequency(ai_papers_2024, c)
        freq_base = get_node_frequency(baseline_papers, c)
        
        norm_2024 = freq_2024 / len(ai_papers_2024) if ai_papers_2024 else 0
        norm_base = freq_base / len(baseline_papers) if baseline_papers else 0
        growth = norm_2024 / norm_base if norm_base > 0 else float('inf')
        
        print(f"{c:<30} | {freq_2024:<4} ({norm_2024:.2%}) | {freq_base:<4} ({norm_base:.2%}) | {growth:.1f}x")

    print("\n--- EDGE STATISTICS & WITNESSES ---")
    
    # Analyze edges in the cycle
    cycle_edges = []
    for i in range(len(concepts)):
        c1 = concepts[i]
        c2 = concepts[(i+1) % len(concepts)]
        cycle_edges.append((c1, c2))
        
    for c1, c2 in cycle_edges:
        count_2024, witnesses = get_edge_stats(ai_papers_2024, c1, c2)
        count_base, _ = get_edge_stats(baseline_papers, c1, c2)
        
        norm_2024 = count_2024 / len(ai_papers_2024)
        norm_base = count_base / len(baseline_papers) if baseline_papers else 0
        
        print(f"\nEdge: [{c1}] <-> [{c2}]")
        print(f"  2024 Count: {count_2024} ({norm_2024:.2%})")
        print(f"  Base Count: {count_base} ({norm_base:.2%})")
        
        print("  Top Witnesses (2024):")
        for w in witnesses[:5]:
            print(f"    - {w}")

    print("\n" + "="*60)

if __name__ == "__main__":
    analyze_ai_killer()
