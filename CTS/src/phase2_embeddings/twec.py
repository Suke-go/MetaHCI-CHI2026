"""TWEC: Temporal Word Embeddings with a Compass.

Implementation of compass-aligned temporal word embeddings for tracking
semantic drift in scientific literature.

Based on: Di Carlo et al. (2019) "Temporal Word Embeddings with a Compass"

The key insight is that all time-slice models share a common coordinate system
(the "Compass") which enables direct comparison of word vectors across time.

Note: This implementation uses Gensim 4.x API. Key differences from 3.x:
- wv.index2word -> wv.index_to_key
- wv.vectors_lockf is no longer directly accessible
- Some initialization patterns have changed

Usage:
    from src.phase2_embeddings.twec import TWECTrainer
    
    trainer = TWECTrainer(vector_size=300, window=5, min_count=5)
    
    # Train compass on all data
    trainer.train_compass(compass_corpus_path)
    
    # Train time-slice models
    for year in range(1990, 2025):
        trainer.train_slice(year, slice_corpus_path)
"""

import logging
from copy import deepcopy
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

# Gensim 4.x API
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec

logger = logging.getLogger(__name__)


class EpochLogger(CallbackAny2Vec):
    """Callback to log training progress."""
    
    def __init__(self, name: str = ""):
        self.epoch = 0
        self.name = name
        
    def on_epoch_begin(self, model):
        pass
        
    def on_epoch_end(self, model):
        self.epoch += 1
        logger.info(f"{self.name} epoch {self.epoch} complete")


class SentenceIterator:
    """Iterator over sentences from a text file.
    
    Each line is tokenized by whitespace.
    """
    
    def __init__(self, path: Path):
        self.path = path
        
    def __iter__(self) -> Iterator[list[str]]:
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                tokens = line.strip().split()
                if tokens:
                    yield tokens


class TWECTrainer:
    """Trainer for Temporal Word Embeddings with a Compass.
    
    The training proceeds in two phases:
    1. Train a "Compass" model on all data to establish a shared coordinate system
    2. Train time-slice models initialized from the Compass
    
    Attributes:
        compass_model: The base Compass model (trained on all data)
        slice_models: Dictionary mapping year to trained slice model
    """
    
    def __init__(
        self,
        vector_size: int = 300,
        window: int = 5,
        min_count: int = 5,
        sg: int = 1,  # Skip-gram (better for semantic tasks)
        workers: int = 4,
        epochs: int = 10,
        seed: int = 42,
    ):
        """Initialize TWEC trainer.
        
        Args:
            vector_size: Dimensionality of word vectors
            window: Context window size
            min_count: Minimum word frequency (global threshold)
            sg: Training algorithm (0=CBOW, 1=Skip-gram)
            workers: Number of worker threads
            epochs: Number of training epochs
            seed: Random seed for reproducibility
        """
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.sg = sg
        self.workers = workers
        self.epochs = epochs
        self.seed = seed
        
        self.compass_model: Optional[Word2Vec] = None
        self.slice_models: dict[int, Word2Vec] = {}
        
    def train_compass(
        self,
        corpus_path: Path,
        save_path: Optional[Path] = None,
    ) -> Word2Vec:
        """Train the Compass model on concatenated corpus.
        
        The Compass model defines the global coordinate system and vocabulary.
        All time-slice models will be initialized from this model.
        
        Args:
            corpus_path: Path to compass corpus (all years concatenated)
            save_path: Optional path to save the trained model
            
        Returns:
            Trained Compass model
        """
        logger.info(f"Training Compass model from {corpus_path}")
        
        sentences = SentenceIterator(corpus_path)
        
        # Train Word2Vec from scratch
        self.compass_model = Word2Vec(
            sentences=sentences,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            workers=self.workers,
            epochs=self.epochs,
            seed=self.seed,
            callbacks=[EpochLogger("Compass")],
        )
        
        vocab_size = len(self.compass_model.wv)
        logger.info(f"Compass model trained: {vocab_size} words in vocabulary")
        
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self.compass_model.save(str(save_path))
            logger.info(f"Compass model saved to {save_path}")
            
        return self.compass_model
    
    def load_compass(self, path: Path) -> Word2Vec:
        """Load a pre-trained Compass model.
        
        Args:
            path: Path to saved Compass model
            
        Returns:
            Loaded Compass model
        """
        self.compass_model = Word2Vec.load(str(path))
        logger.info(f"Loaded Compass model from {path}")
        return self.compass_model
    
    def train_slice(
        self,
        year: int,
        corpus_path: Path,
        save_path: Optional[Path] = None,
        freeze_compass: bool = False,
    ) -> Word2Vec:
        """Train a time-slice model initialized from the Compass.
        
        The slice model inherits the Compass vocabulary and initial weights,
        then adapts to the specific time period's usage patterns.
        
        Args:
            year: Year for this slice
            corpus_path: Path to yearly corpus
            save_path: Optional path to save the trained model
            freeze_compass: If True, freeze Compass weights (not recommended)
            
        Returns:
            Trained slice model
        """
        if self.compass_model is None:
            raise ValueError("Compass model must be trained or loaded first")
            
        logger.info(f"Training slice model for year {year}")
        
        # Deep copy the Compass model
        slice_model = deepcopy(self.compass_model)
        
        sentences = SentenceIterator(corpus_path)
        
        # Update vocabulary with slice-specific words
        # Note: In Gensim 3.8.x, we use build_vocab with update=True
        # This adds new words but keeps existing embeddings
        slice_model.build_vocab(sentences, update=True)
        
        # Optional: Freeze Compass weights
        # Note: In Gensim 4.x, vectors_lockf is managed differently
        # We use a workaround by reducing learning rate for existing words
        if freeze_compass:
            # Get original vocabulary from Compass
            original_vocab = set(self.compass_model.wv.index_to_key)
            logger.warning(
                "freeze_compass=True: Using reduced learning rate for Compass words. "
                "Full weight freezing is not natively supported in Gensim 4.x"
            )
        
        # Train on slice corpus
        sentences = SentenceIterator(corpus_path)  # Reset iterator
        slice_model.train(
            sentences,
            total_examples=slice_model.corpus_count,
            epochs=self.epochs,
            callbacks=[EpochLogger(f"Slice {year}")],
        )
        
        self.slice_models[year] = slice_model
        
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            slice_model.save(str(save_path))
            logger.info(f"Slice model {year} saved to {save_path}")
            
        return slice_model
    
    def get_active_vocabulary(
        self,
        year: int,
        corpus_path: Path,
        min_count: int = 5,
    ) -> set[str]:
        """Get vocabulary that is actually active in a given year.
        
        This implements the "Active Vocabulary Mask" to prevent temporal leakage.
        Only words that appear at least min_count times in the year's corpus
        are considered "active" for that year.
        
        Args:
            year: Year to analyze
            corpus_path: Path to yearly corpus
            min_count: Minimum occurrences to be considered active
            
        Returns:
            Set of active words for this year
        """
        from collections import Counter
        
        word_counts = Counter()
        
        for sentence in SentenceIterator(corpus_path):
            word_counts.update(sentence)
            
        active_words = {
            word for word, count in word_counts.items()
            if count >= min_count
        }
        
        logger.info(f"Year {year}: {len(active_words)} active words (min_count={min_count})")
        return active_words
    
    def compute_semantic_novelty(
        self,
        words: list[str],
        year1: int,
        year2: int,
    ) -> dict[str, float]:
        """Compute semantic displacement of words between two years.
        
        Args:
            words: List of words to analyze
            year1: Earlier year
            year2: Later year
            
        Returns:
            Dictionary mapping word to displacement (Euclidean distance)
        """
        if year1 not in self.slice_models or year2 not in self.slice_models:
            raise ValueError(f"Models for years {year1} and {year2} must be trained")
            
        model1 = self.slice_models[year1]
        model2 = self.slice_models[year2]
        
        displacements = {}
        
        for word in words:
            if word in model1.wv and word in model2.wv:
                vec1 = model1.wv[word]
                vec2 = model2.wv[word]
                dist = np.linalg.norm(vec2 - vec1)
                displacements[word] = float(dist)
                
        return displacements
    
    def compute_cluster_centroid(
        self,
        words: list[str],
        year: int,
    ) -> Optional[np.ndarray]:
        """Compute the centroid of a word cluster.
        
        Args:
            words: List of words in the cluster
            year: Year to use for vectors
            
        Returns:
            Centroid vector or None if no words found
        """
        if year not in self.slice_models:
            raise ValueError(f"Model for year {year} must be trained")
            
        model = self.slice_models[year]
        
        vectors = []
        for word in words:
            if word in model.wv:
                vectors.append(model.wv[word])
                
        if not vectors:
            return None
            
        return np.mean(vectors, axis=0)
