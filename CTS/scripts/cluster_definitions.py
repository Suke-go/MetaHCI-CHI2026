"""
Cluster Definitions for Route C: Auditable Atlas.

Defines 5 target clusters with keyword-based paper filtering
for generating cluster-specific claim cards.
"""

from pathlib import Path
import json
import re
from typing import Optional


# --- CLUSTER DEFINITIONS ---

CLUSTER_FILTERS = {
    "ai_human_ai": {
        "keywords": [
            "artificial intelligence", "machine learning", "llm", "chatbot",
            "recommendation", "neural network", "deep learning", "generative ai",
            "conversational", "intelligent", "predictive", "algorithmic",
            "chatgpt", "gpt", "large language model", "language model",
            "text generation", "image generation", "ai-generated", "ai-assisted",
            "automated", "automation", "classifier", "classification",
            "prediction", "personalization", "personalized"
        ],
        "description": "AI / Human-AI Interaction",
        "min_matches": 2
    },
    "ubicomp_iot": {
        "keywords": [
            "ubiquitous", "wearable", "sensor", "iot", "smart home",
            "mobile", "context-aware", "ambient", "pervasive", "smartwatch",
            "fitness tracker", "activity recognition", "gesture recognition",
            "location-based", "proximity", "bluetooth", "wifi",
            "accelerometer", "gyroscope", "physiological", "biosensor",
            "internet of things", "embedded", "tangible"
        ],
        "description": "Ubicomp / IoT / Wearables",
        "min_matches": 2
    },
    "social_critical": {
        "keywords": [
            "social media", "online", "community", "platform", "moderation",
            "misinformation", "harassment", "fairness", "bias", "equity",
            "marginalized", "activism", "policy", "governance", "algorithmic bias",
            "gender", "race", "discrimination", "inclusion", "diversity",
            "justice", "power", "oppression", "decolonial", "feminist",
            "content moderation", "hate speech", "toxicity", "abuse",
            "vulnerable", "underserved", "underrepresented"
        ],
        "description": "Social / Critical Computing",
        "min_matches": 2
    },
    "vr_immersive": {
        "keywords": [
            "virtual reality", "augmented reality", "mixed reality", "vr",
            "ar", "immersive", "avatar", "embodiment", "3d", "spatial",
            "head-mounted", "haptic", "metaverse", "telepresence",
            "presence", "immersion", "virtual environment", "360",
            "stereoscopic", "holographic", "xr", "extended reality",
            "virtual world", "social vr", "collaborative vr"
        ],
        "description": "VR / Immersive Technologies",
        "min_matches": 2
    },
    "trust_safety": {
        "keywords": [
            "privacy", "security", "trust", "consent", "surveillance",
            "safety", "authentication", "encryption", "transparency",
            "dark pattern", "deceptive", "manipulation", "tracking",
            "data collection", "personal data", "gdpr", "compliance",
            "breach", "vulnerability", "phishing", "scam", "fraud",
            "child safety", "parental control", "age verification",
            "end-to-end", "anonymity", "pseudonymity"
        ],
        "description": "Trust / Safety / Privacy",
        "min_matches": 2
    }
}


def paper_matches_cluster(paper: dict, cluster_name: str) -> bool:
    """
    Check if a paper matches a cluster's keywords.
    
    Args:
        paper: Paper dict with 'title' and 'abstract' fields
        cluster_name: Key from CLUSTER_FILTERS
        
    Returns:
        True if paper matches the cluster criteria
    """
    if cluster_name not in CLUSTER_FILTERS:
        return False
        
    cluster = CLUSTER_FILTERS[cluster_name]
    keywords = cluster["keywords"]
    min_matches = cluster.get("min_matches", 2)
    
    # Combine title and abstract for matching
    text = (paper.get("title", "") + " " + paper.get("abstract", "")).lower()
    
    # Count keyword matches
    match_count = 0
    for kw in keywords:
        if kw.lower() in text:
            match_count += 1
            if match_count >= min_matches:
                return True
    
    return False


def filter_papers_by_cluster(papers: list, cluster_name: str) -> list:
    """
    Filter papers to those matching a cluster's keywords.
    
    Args:
        papers: List of paper dicts
        cluster_name: Key from CLUSTER_FILTERS
        
    Returns:
        Filtered list of papers
    """
    return [p for p in papers if paper_matches_cluster(p, cluster_name)]


def load_year_corpus(corpus_dir: Path, year: int) -> list:
    """Load papers from a year's JSONL file."""
    path = corpus_dir / f"{year}.jsonl"
    papers = []
    
    if not path.exists():
        return papers
        
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                papers.append(json.loads(line))
            except:
                continue
                
    return papers


def get_cluster_stats(papers: list) -> dict:
    """Get statistics about cluster filtering coverage."""
    stats = {}
    
    for cluster_name, cluster_info in CLUSTER_FILTERS.items():
        filtered = filter_papers_by_cluster(papers, cluster_name)
        stats[cluster_name] = {
            "description": cluster_info["description"],
            "paper_count": len(filtered),
            "percentage": len(filtered) / len(papers) * 100 if papers else 0
        }
    
    return stats


if __name__ == "__main__":
    # Test the cluster filtering
    corpus_dir = Path("data/raw/by_year")
    
    if corpus_dir.exists():
        papers = load_year_corpus(corpus_dir, 2024)
        print(f"Total papers in 2024: {len(papers)}")
        
        stats = get_cluster_stats(papers)
        print("\nCluster Coverage:")
        print("-" * 50)
        for name, info in stats.items():
            print(f"{info['description']:30s}: {info['paper_count']:4d} papers ({info['percentage']:.1f}%)")
