"""Train TWEC (Temporal Word Embeddings with a Compass) models.

This script trains:
1. A Compass model on all data (establishes shared coordinate system)
2. Time-slice models for each year (initialized from Compass)

Usage:
    python -m src.phase2_embeddings.train_twec
    python -m src.phase2_embeddings.train_twec --start-year 2000 --end-year 2020
"""

import argparse
import logging
from pathlib import Path

from .twec import TWECTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def train_twec_pipeline(
    corpus_dir: Path,
    models_dir: Path,
    start_year: int = 1990,
    end_year: int = 2024,
    vector_size: int = 100,  # Smaller for faster training
    window: int = 5,
    min_count: int = 5,
    epochs: int = 10,
):
    """Train full TWEC pipeline.
    
    Args:
        corpus_dir: Directory containing yearly corpus files
        models_dir: Directory to save trained models
        start_year: First year to train
        end_year: Last year to train
        vector_size: Dimensionality of word vectors
        window: Context window size
        min_count: Minimum word frequency
        epochs: Training epochs
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize trainer
    trainer = TWECTrainer(
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        epochs=epochs,
    )
    
    # 1. Train Compass model on all data
    compass_path = corpus_dir / "compass.txt"
    if not compass_path.exists():
        raise FileNotFoundError(f"Compass corpus not found: {compass_path}")
    
    logger.info("=" * 60)
    logger.info("PHASE 1: Training Compass Model")
    logger.info("=" * 60)
    
    compass_model_path = models_dir / "compass.model"
    trainer.train_compass(compass_path, save_path=compass_model_path)
    
    vocab_size = len(trainer.compass_model.wv)
    logger.info(f"Compass vocabulary: {vocab_size} words")
    
    # 2. Train time-slice models
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 2: Training Time-Slice Models")
    logger.info("=" * 60)
    
    slices_dir = models_dir / "slices"
    slices_dir.mkdir(exist_ok=True)
    
    trained_years = []
    skipped_years = []
    
    for year in range(start_year, end_year + 1):
        year_corpus = corpus_dir / f"{year}.txt"
        
        if not year_corpus.exists():
            logger.warning(f"Year {year}: corpus not found, skipping")
            skipped_years.append(year)
            continue
            
        # Check if corpus has enough data
        with open(year_corpus, "r", encoding="utf-8") as f:
            line_count = sum(1 for _ in f)
        
        if line_count < 10:
            logger.warning(f"Year {year}: only {line_count} documents, skipping")
            skipped_years.append(year)
            continue
        
        logger.info(f"Training year {year} ({line_count} documents)")
        
        slice_model_path = slices_dir / f"{year}.model"
        trainer.train_slice(year, year_corpus, save_path=slice_model_path)
        trained_years.append(year)
    
    # 3. Compute active vocabulary for each year
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 3: Computing Active Vocabularies")
    logger.info("=" * 60)
    
    active_vocab_sizes = {}
    for year in trained_years:
        year_corpus = corpus_dir / f"{year}.txt"
        active_vocab = trainer.get_active_vocabulary(year, year_corpus, min_count=min_count)
        active_vocab_sizes[year] = len(active_vocab)
    
    # Summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Compass model: {compass_model_path}")
    logger.info(f"Slice models: {slices_dir}")
    logger.info(f"Years trained: {len(trained_years)}")
    logger.info(f"Years skipped: {len(skipped_years)}")
    
    if active_vocab_sizes:
        logger.info(f"Active vocabulary range: {min(active_vocab_sizes.values())} - {max(active_vocab_sizes.values())} words")
    
    return trainer


def main():
    parser = argparse.ArgumentParser(description="Train TWEC models")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/corpus"),
        help="Directory containing corpus files",
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=Path("models"),
        help="Directory to save models",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=1990,
        help="First year to train",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=2024,
        help="Last year to train",
    )
    parser.add_argument(
        "--vector-size",
        type=int,
        default=100,
        help="Dimensionality of word vectors",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Training epochs",
    )
    
    args = parser.parse_args()
    
    train_twec_pipeline(
        corpus_dir=args.corpus,
        models_dir=args.models,
        start_year=args.start_year,
        end_year=args.end_year,
        vector_size=args.vector_size,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
