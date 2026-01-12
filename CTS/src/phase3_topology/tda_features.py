"""Topological feature extraction using Persistence Homology.

Computes persistent homology features for word embedding clusters,
including H0 (connected components), H1 (loops), and H2 (voids).

Features are converted to Persistence Landscapes for use in downstream
statistical analysis (J-PCMCI+).
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.distance import pdist, squareform

logger = logging.getLogger(__name__)

# Conditional imports for GUDHI
try:
    import gudhi
    from gudhi.representations import Landscape
    HAS_GUDHI = True
except ImportError:
    HAS_GUDHI = False
    logger.warning("GUDHI not installed. TDA features will be unavailable.")


def angular_distance(u: np.ndarray, v: np.ndarray) -> float:
    """Compute angular distance between two vectors.
    
    Angular distance is a proper metric (satisfies triangle inequality),
    unlike cosine distance (1 - cos), which does not.
    
    Args:
        u: First vector
        v: Second vector
        
    Returns:
        Angular distance in [0, 1], where 0 = identical, 1 = opposite
    """
    cos_sim = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-10)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)  # Numerical stability
    return np.arccos(cos_sim) / np.pi


def angular_distance_matrix(points: np.ndarray) -> np.ndarray:
    """Compute pairwise angular distance matrix.
    
    Args:
        points: Point cloud array (N x D)
        
    Returns:
        N x N distance matrix
    """
    n = len(points)
    dist_matrix = np.zeros((n, n))
    
    # Normalize all vectors for efficient computation
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    normalized = points / (norms + 1e-10)
    
    # Compute cosine similarity matrix
    cos_sim_matrix = np.dot(normalized, normalized.T)
    cos_sim_matrix = np.clip(cos_sim_matrix, -1.0, 1.0)
    
    # Convert to angular distance
    dist_matrix = np.arccos(cos_sim_matrix) / np.pi
    
    return dist_matrix


class TopologyExtractor:
    """Extract topological features from word embedding clusters."""
    
    def __init__(
        self,
        max_dimension: int = 2,
        max_edge_length: float = 1.5,
        num_landscapes: int = 5,
        landscape_resolution: int = 100,
        use_witness: bool = True,
        num_landmarks: int = 30,
    ):
        """Initialize topology extractor.
        
        Args:
            max_dimension: Maximum homology dimension to compute (0, 1, or 2)
            max_edge_length: Maximum edge length in Rips filtration
            num_landscapes: Number of persistence landscape functions
            landscape_resolution: Discretization resolution for landscapes
            use_witness: Use Witness Complex instead of full Rips (faster)
            num_landmarks: Number of landmark points for Witness Complex
        """
        if not HAS_GUDHI:
            raise ImportError("GUDHI is required for topology extraction")
            
        self.max_dimension = max_dimension
        self.max_edge_length = max_edge_length
        self.num_landscapes = num_landscapes
        self.landscape_resolution = landscape_resolution
        self.use_witness = use_witness
        self.num_landmarks = num_landmarks
        
    def select_landmarks_maxmin(
        self,
        points: np.ndarray,
        n_landmarks: int,
    ) -> np.ndarray:
        """Select landmark points using MaxMin (farthest point) sampling.
        
        Args:
            points: Point cloud array (N x D)
            n_landmarks: Number of landmarks to select
            
        Returns:
            Indices of selected landmark points
        """
        n_points = len(points)
        n_landmarks = min(n_landmarks, n_points)
        
        # Start with a random point
        landmarks = [np.random.randint(n_points)]
        
        # Compute all pairwise distances (angular distance)
        dist_matrix = angular_distance_matrix(points)
        
        # Greedily select farthest points
        while len(landmarks) < n_landmarks:
            # Distance to nearest landmark for each point
            min_dists = np.min(dist_matrix[:, landmarks], axis=1)
            # Select point with maximum distance to landmarks
            next_landmark = np.argmax(min_dists)
            landmarks.append(next_landmark)
            
        return np.array(landmarks)
    
    def compute_persistence(
        self,
        points: np.ndarray,
        dimension: int = 1,
    ) -> list[tuple[float, float]]:
        """Compute persistence intervals for a point cloud.
        
        Args:
            points: Point cloud array (N x D)
            dimension: Homology dimension (0, 1, or 2)
            
        Returns:
            List of (birth, death) intervals
        """
        if len(points) < 3:
            return []
            
        # Compute distance matrix (angular distance - proper metric)
        dist_matrix = angular_distance_matrix(points)
        
        if self.use_witness and len(points) > self.num_landmarks:
            # Use Witness Complex for efficiency
            landmarks = self.select_landmarks_maxmin(points, self.num_landmarks)
            landmark_points = points[landmarks]
            
            # Witness complex uses distances from witnesses to landmarks
            witness_complex = gudhi.EuclideanWitnessComplex(
                witnesses=points,
                landmarks=landmark_points,
            )
            simplex_tree = witness_complex.create_simplex_tree(
                max_alpha_square=self.max_edge_length ** 2,
                limit_dimension=dimension + 1,
            )
        else:
            # Full Rips complex
            rips_complex = gudhi.RipsComplex(
                distance_matrix=dist_matrix,
                max_edge_length=self.max_edge_length,
            )
            simplex_tree = rips_complex.create_simplex_tree(
                max_dimension=dimension + 1
            )
            
        # Compute persistence
        simplex_tree.persistence()
        
        # Extract intervals for requested dimension
        intervals = simplex_tree.persistence_intervals_in_dimension(dimension)
        
        # Filter out infinite intervals for landscape computation
        finite_intervals = [
            (birth, death) 
            for birth, death in intervals 
            if np.isfinite(death)
        ]
        
        return finite_intervals
    
    def compute_landscape(
        self,
        intervals: list[tuple[float, float]],
        sample_range: Optional[tuple[float, float]] = None,
    ) -> np.ndarray:
        """Convert persistence intervals to a Persistence Landscape vector.
        
        Args:
            intervals: List of (birth, death) intervals
            sample_range: Range for landscape sampling (default: [0, max_edge_length])
            
        Returns:
            Flattened landscape vector
        """
        if not intervals:
            # Return zero vector if no intervals
            return np.zeros(self.num_landscapes * self.landscape_resolution)
            
        if sample_range is None:
            sample_range = [0, self.max_edge_length]
            
        landscape = Landscape(
            num_landscapes=self.num_landscapes,
            resolution=self.landscape_resolution,
            sample_range=sample_range,
        )
        
        # Landscape expects list of interval arrays
        intervals_array = np.array(intervals)
        landscape_vector = landscape.fit_transform([intervals_array])
        
        return landscape_vector.flatten()
    
    def compute_h1_complexity(
        self,
        points: np.ndarray,
    ) -> float:
        """Compute H1 topological complexity (loop structure).
        
        This measures the "loopiness" of the concept space,
        which may indicate conceptual voids or research opportunities.
        
        Args:
            points: Point cloud array (N x D)
            
        Returns:
            L2 norm of H1 persistence landscape
        """
        if len(points) < 4:
            return 0.0
            
        intervals = self.compute_persistence(points, dimension=1)
        landscape = self.compute_landscape(intervals)
        
        # L2 norm as complexity measure
        return float(np.linalg.norm(landscape))
    
    def compute_semantic_density(
        self,
        points: np.ndarray,
    ) -> float:
        """Compute semantic density (mean pairwise similarity).
        
        Higher density indicates more conceptual consensus.
        
        Args:
            points: Point cloud array (N x D)
            
        Returns:
            Mean cosine similarity within cluster
        """
        if len(points) < 2:
            return 0.0
            
        # Compute angular distances and convert to similarities
        dist_matrix = angular_distance_matrix(points)
        # Extract upper triangle (excluding diagonal)
        upper_indices = np.triu_indices(len(points), k=1)
        distances = dist_matrix[upper_indices]
        similarities = 1.0 - distances
        
        return float(np.mean(similarities))


def compute_cluster_features(
    cluster_words: list[str],
    model,  # Gensim Word2Vec model
    extractor: TopologyExtractor,
    active_vocabulary: Optional[set[str]] = None,
) -> dict:
    """Compute all topological features for a word cluster.
    
    Args:
        cluster_words: List of words in the cluster
        model: Trained word embedding model
        extractor: TopologyExtractor instance
        active_vocabulary: Optional set of active words to filter
        
    Returns:
        Dictionary of computed features
    """
    # Filter to active vocabulary if provided
    if active_vocabulary:
        cluster_words = [w for w in cluster_words if w in active_vocabulary]
        
    # Get vectors for words in vocabulary
    vectors = []
    valid_words = []
    
    for word in cluster_words:
        if word in model.wv:
            vectors.append(model.wv[word])
            valid_words.append(word)
            
    if len(vectors) < 3:
        return {
            "n_words": len(valid_words),
            "h1_complexity": 0.0,
            "semantic_density": 0.0,
            "valid": False,
        }
        
    points = np.array(vectors)
    
    return {
        "n_words": len(valid_words),
        "h1_complexity": extractor.compute_h1_complexity(points),
        "semantic_density": extractor.compute_semantic_density(points),
        "valid": True,
    }
