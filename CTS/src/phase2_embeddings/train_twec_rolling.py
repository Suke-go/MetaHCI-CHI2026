"""Train TWEC with Rolling Compass (no information leakage).

This script ensures that year t's model is trained ONLY on data from years ≤ t.
This eliminates the potential for future information affecting past representations.

Key difference from standard TWEC:
- Standard TWEC: Single compass trained on ALL years → info leakage
- Rolling TWEC: For year t, compass is trained on years [start_year, t]

Usage:
    python -m src.phase2_embeddings.train_twec_rolling --start-year 1999 --end-year 2024
"""

import argparse
import logging
from pathlib import Path
from typing import Optional
import shutil

from gensim.models import Word2Vec
from .twec import TWECTrainer, SentenceIterator, EpochLogger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def create_rolling_compass_corpus(
    corpus_dir: Path,
    output_path: Path,
    start_year: int,
    end_year: int,
) -> int:
    """Create a compass corpus from years [start_year, end_year].
    
    Args:
        corpus_dir: Directory containing yearly corpus files
        output_path: Path to save the rolling compass corpus
        start_year: First year to include
        end_year: Last year to include (inclusive)
        
    Returns:
        Number of lines in the created corpus
    """
    line_count = 0
    with open(output_path, "w", encoding="utf-8") as out_f:
        for year in range(start_year, end_year + 1):
            year_corpus = corpus_dir / f"{year}.txt"
            if year_corpus.exists():
                with open(year_corpus, "r", encoding="utf-8") as in_f:
                    for line in in_f:
                        out_f.write(line)
                        line_count += 1
    return line_count


def train_rolling_twec_pipeline(
    corpus_dir: Path,
    models_dir: Path,
    start_year: int = 1999,
    end_year: int = 2024,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 5,
    epochs: int = 10,
):
    """Train TWEC with rolling compass (no information leakage).
    
    For each year t, we:
    1. Create a compass from years [start_year, t]
    2. Train the slice model for year t using that compass
    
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
    slices_dir = models_dir / "slices_rolling"
    slices_dir.mkdir(exist_ok=True)
    
    # Temporary directory for rolling compasses
    temp_compass_dir = models_dir / "temp_compass"
    temp_compass_dir.mkdir(exist_ok=True)
    
    trained_years = []
    skipped_years = []
    
    logger.info("=" * 60)
    logger.info("ROLLING COMPASS TWEC TRAINING")
    logger.info("=" * 60)
    logger.info(f"Training range: {start_year} - {end_year}")
    logger.info("Each year t will use compass trained on data ≤ t")
    logger.info("")
    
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
        
        logger.info(f"Training year {year}...")
        
        # Step 1: Create rolling compass corpus [start_year, year]
        rolling_compass_path = temp_compass_dir / f"compass_{year}.txt"
        corpus_lines = create_rolling_compass_corpus(
            corpus_dir, rolling_compass_path, start_year, year
        )
        logger.info(f"  Rolling compass: {start_year}-{year} ({corpus_lines} lines)")
        
        # Step 2: Train compass model on rolling data
        trainer = TWECTrainer(
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            epochs=epochs,
        )
        
        # Train compass (silently)
        sentences = SentenceIterator(rolling_compass_path)
        trainer.compass_model = Word2Vec(
            sentences=sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=1,
            workers=4,
            epochs=epochs,
            seed=42,
        )
        
        # Step 3: Train slice model for this year
        slice_model_path = slices_dir / f"{year}.model"
        trainer.train_slice(year, year_corpus, save_path=slice_model_path)
        trained_years.append(year)
        
        # Clean up temporary compass corpus to save space
        rolling_compass_path.unlink()
        
        logger.info(f"  Saved: {slice_model_path}")
    
    # Save the final compass (using all data up to end_year) as the main compass
    logger.info("")
    logger.info("Saving final rolling compass model...")
    final_compass_path = models_dir / "compass_rolling.model"
    
    # Create final compass using all available data
    final_compass_corpus = temp_compass_dir / "compass_final.txt"
    create_rolling_compass_corpus(corpus_dir, final_compass_corpus, start_year, end_year)
    
    final_sentences = SentenceIterator(final_compass_corpus)
    final_compass = Word2Vec(
        sentences=final_sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=1,
        workers=4,
        epochs=epochs,
        seed=42,
    )
    final_compass.save(str(final_compass_path))
    final_compass_corpus.unlink()
    
    # Cleanup temp directory
    shutil.rmtree(temp_compass_dir)
    
    # Summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("ROLLING COMPASS TRAINING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Final compass: {final_compass_path}")
    logger.info(f"Slice models: {slices_dir}")
    logger.info(f"Years trained: {len(trained_years)}")
    logger.info(f"Years skipped: {len(skipped_years)}")
    
    return trained_years


def main():
    parser = argparse.ArgumentParser(description="Train Rolling Compass TWEC models")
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
        default=1999,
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
    
    train_rolling_twec_pipeline(
        corpus_dir=args.corpus,
        models_dir=args.models,
        start_year=args.start_year,
        end_year=args.end_year,
        vector_size=args.vector_size,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
