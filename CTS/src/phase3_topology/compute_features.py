"""Compute TDA and semantic features from TWEC embeddings.

This script computes:
1. Semantic Density (mean pairwise similarity within topic clusters)
2. H1 Topological Complexity (persistence landscape L2 norm)
3. Semantic Novelty (centroid displacement from previous year)

Usage:
    python -m src.phase3_topology.compute_features
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from gensim.models import Word2Vec
from .tda_features import TopologyExtractor, compute_cluster_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Default topic seeds based on HCI research areas
# These will be expanded using nearest neighbors in the embedding space
DEFAULT_TOPIC_SEEDS = {
    "interaction": ["interaction", "interface", "user", "input", "gesture"],
    "visualization": ["visualization", "visual", "display", "graph", "chart"],
    "accessibility": ["accessibility", "disability", "assistive", "blind", "deaf"],
    "mobile": ["mobile", "smartphone", "phone", "tablet", "touch"],
    "social": ["social", "community", "collaboration", "communication", "sharing"],
    "privacy": ["privacy", "security", "authentication", "trust", "consent"],
    "health": ["health", "medical", "patient", "wellness", "fitness"],
    "learning": ["learning", "education", "student", "teaching", "classroom"],
    "gaming": ["game", "gaming", "play", "player", "virtual"],
    "ai_ml": ["machine", "learning", "intelligent", "recommendation", "prediction"],
}


def expand_topic_cluster(
    seeds: list[str],
    model: Word2Vec,
    topn: int = 50,
) -> list[str]:
    """Expand topic seeds using nearest neighbors in embedding space.
    
    Args:
        seeds: Seed words for the topic
        model: Word2Vec model
        topn: Number of neighbors per seed
        
    Returns:
        Expanded list of topic words
    """
    cluster_words = set(seeds)
    
    for seed in seeds:
        if seed in model.wv:
            try:
                neighbors = model.wv.most_similar(seed, topn=topn)
                for word, _ in neighbors:
                    cluster_words.add(word)
            except KeyError:
                continue
    
    return list(cluster_words)


def compute_year_features(
    year: int,
    model: Word2Vec,
    topic_clusters: dict[str, list[str]],
    extractor: TopologyExtractor,
    active_vocabulary: Optional[set[str]] = None,
) -> dict:
    """Compute all features for a single year.
    
    Args:
        year: Year being analyzed
        model: TWEC slice model for this year
        topic_clusters: Dictionary mapping topic name to word list
        extractor: TopologyExtractor instance
        active_vocabulary: Optional active vocabulary mask
        
    Returns:
        Dictionary of features for all topics
    """
    year_features = {"year": year, "topics": {}}
    
    for topic_name, cluster_words in topic_clusters.items():
        features = compute_cluster_features(
            cluster_words=cluster_words,
            model=model,
            extractor=extractor,
            active_vocabulary=active_vocabulary,
        )
        year_features["topics"][topic_name] = features
        
    return year_features


def compute_novelty(
    current_year_features: dict,
    previous_year_features: dict,
    models: dict[int, Word2Vec],
    topic_clusters: dict[str, list[str]],
) -> dict[str, float]:
    """Compute semantic novelty (centroid displacement).
    
    Args:
        current_year_features: Features for current year
        previous_year_features: Features for previous year
        models: Dictionary mapping year to model
        topic_clusters: Topic cluster definitions
        
    Returns:
        Dictionary mapping topic to novelty score
    """
    current_year = current_year_features["year"]
    previous_year = previous_year_features["year"]
    
    novelty_scores = {}
    
    current_model = models.get(current_year)
    previous_model = models.get(previous_year)
    
    if not current_model or not previous_model:
        return novelty_scores
    
    for topic_name, cluster_words in topic_clusters.items():
        # Compute centroids
        current_vectors = []
        previous_vectors = []
        
        for word in cluster_words:
            if word in current_model.wv:
                current_vectors.append(current_model.wv[word])
            if word in previous_model.wv:
                previous_vectors.append(previous_model.wv[word])
        
        if current_vectors and previous_vectors:
            current_centroid = np.mean(current_vectors, axis=0)
            previous_centroid = np.mean(previous_vectors, axis=0)
            displacement = np.linalg.norm(current_centroid - previous_centroid)
            novelty_scores[topic_name] = float(displacement)
        else:
            novelty_scores[topic_name] = 0.0
    
    return novelty_scores


def run_feature_pipeline(
    models_dir: Path,
    output_dir: Path,
    start_year: int = 2000,
    end_year: int = 2020,
):
    """Run the full feature extraction pipeline.
    
    Args:
        models_dir: Directory containing trained TWEC models
        output_dir: Directory to save feature outputs
        start_year: First year to analyze
        end_year: Last year to analyze
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Compass model for topic expansion
    compass_path = models_dir / "compass.model"
    if not compass_path.exists():
        raise FileNotFoundError(f"Compass model not found: {compass_path}")
    
    logger.info("Loading Compass model...")
    compass_model = Word2Vec.load(str(compass_path))
    
    # Expand topic clusters using Compass
    logger.info("Expanding topic clusters...")
    topic_clusters = {}
    for topic_name, seeds in DEFAULT_TOPIC_SEEDS.items():
        cluster = expand_topic_cluster(seeds, compass_model, topn=30)
        topic_clusters[topic_name] = cluster
        logger.info(f"  {topic_name}: {len(cluster)} words")
    
    # Save topic clusters for reference
    clusters_path = output_dir / "topic_clusters.json"
    with open(clusters_path, "w", encoding="utf-8") as f:
        json.dump(topic_clusters, f, indent=2, ensure_ascii=False)
    
    # Load slice models
    logger.info("Loading slice models...")
    models = {}
    slices_dir = models_dir / "slices"
    
    for year in range(start_year, end_year + 1):
        model_path = slices_dir / f"{year}.model"
        if model_path.exists():
            models[year] = Word2Vec.load(str(model_path))
            logger.info(f"  Loaded {year}")
        else:
            logger.warning(f"  {year} not found, skipping")
    
    # Initialize TDA extractor
    extractor = TopologyExtractor(
        max_dimension=1,
        max_edge_length=1.0,
        use_witness=True,
        num_landmarks=20,
    )
    
    # Compute features for each year
    logger.info("Computing features...")
    all_features = []
    previous_features = None
    
    for year in sorted(models.keys()):
        logger.info(f"Processing year {year}...")
        
        year_features = compute_year_features(
            year=year,
            model=models[year],
            topic_clusters=topic_clusters,
            extractor=extractor,
        )
        
        # Add novelty if we have previous year
        if previous_features:
            novelty = compute_novelty(
                year_features, 
                previous_features,
                models,
                topic_clusters,
            )
            for topic_name, score in novelty.items():
                year_features["topics"][topic_name]["novelty"] = score
        
        all_features.append(year_features)
        previous_features = year_features
    
    # Save raw features
    features_path = output_dir / "features.json"
    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(all_features, f, indent=2)
    logger.info(f"Saved features to {features_path}")
    
    # Convert to panel data format for J-PCMCI+
    logger.info("Converting to panel data format...")
    panel_data = []
    
    for year_data in all_features:
        year = year_data["year"]
        for topic_name, features in year_data["topics"].items():
            panel_data.append({
                "year": year,
                "topic": topic_name,
                "n_words": features.get("n_words", 0),
                "h1_complexity": features.get("h1_complexity", 0.0),
                "semantic_density": features.get("semantic_density", 0.0),
                "novelty": features.get("novelty", 0.0),
            })
    
    panel_df = pd.DataFrame(panel_data)
    panel_path = output_dir / "panel_data.csv"
    panel_df.to_csv(panel_path, index=False)
    logger.info(f"Saved panel data to {panel_path}")
    
    # Summary statistics
    logger.info("")
    logger.info("=" * 60)
    logger.info("FEATURE EXTRACTION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Years analyzed: {len(models)}")
    logger.info(f"Topics: {len(topic_clusters)}")
    logger.info(f"Total observations: {len(panel_data)}")
    
    return panel_df


def main():
    parser = argparse.ArgumentParser(description="Compute TDA features")
    parser.add_argument(
        "--models",
        type=Path,
        default=Path("models"),
        help="Directory containing TWEC models",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/topology"),
        help="Directory to save feature outputs",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2000,
        help="First year to analyze",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=2020,
        help="Last year to analyze",
    )
    
    args = parser.parse_args()
    
    run_feature_pipeline(
        models_dir=args.models,
        output_dir=args.output,
        start_year=args.start_year,
        end_year=args.end_year,
    )


if __name__ == "__main__":
    main()
