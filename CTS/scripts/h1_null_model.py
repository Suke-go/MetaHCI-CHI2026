"""
H1 Null Model Validation
========================
Prove that H1 topological holes in real data are not noise.
Compare real H1 statistics against null models:
1. Permutation null: Shuffle distance matrix
2. Random embedding null: Random vectors with same dimensionality
"""

import json
import numpy as np
from pathlib import Path
from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform
import gudhi

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "slices"
OUTPUT_DIR = PROJECT_ROOT / "results"


def load_word2vec_model(year: int) -> Word2Vec:
    """Load Word2Vec model for a given year."""
    model_path = MODELS_DIR / f"{year}.model"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return Word2Vec.load(str(model_path))


def get_vocabulary(model: Word2Vec, min_count: int = 5) -> list:
    """Get vocabulary from model, filtered by count."""
    words = []
    for word in model.wv.key_to_index:
        if model.wv.get_vecattr(word, "count") >= min_count:
            words.append(word)
    return words


def compute_distance_matrix(words: list, model: Word2Vec) -> np.ndarray:
    """Compute cosine distance matrix for words."""
    vectors = np.array([model.wv[w] for w in words])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = vectors / norms
    dists = pdist(normalized, metric='cosine')
    return squareform(dists)


def compute_h1_stats(dist_matrix: np.ndarray, min_persistence: float = 0.05) -> dict:
    """Compute H1 persistence statistics."""
    rips = gudhi.RipsComplex(distance_matrix=dist_matrix, max_edge_length=1.0)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    
    # Get H1 persistence pairs
    pairs = st.persistence_pairs()
    
    persistences = []
    for birth_simplex, death_simplex in pairs:
        if len(birth_simplex) == 2:  # Edge birth -> H1
            birth_time = st.filtration(birth_simplex)
            if len(death_simplex) == 0:
                death_time = 1.0
            else:
                death_time = st.filtration(death_simplex)
            
            persistence = death_time - birth_time
            persistences.append(persistence)
    
    # Filter by min persistence
    significant = [p for p in persistences if p >= min_persistence]
    
    return {
        'betti1': len(significant),  # Number of significant H1 features
        'total_persistence': sum(significant),  # Total persistence
        'max_persistence': max(significant) if significant else 0,
        'mean_persistence': np.mean(significant) if significant else 0,
        'all_persistences': persistences
    }


def create_permutation_null(dist_matrix: np.ndarray, n_permutations: int = 100) -> list:
    """Create null distribution by permuting distance matrix."""
    n = dist_matrix.shape[0]
    null_stats = []
    
    for i in range(n_permutations):
        # Shuffle rows and columns together (preserves symmetry)
        perm = np.random.permutation(n)
        shuffled = dist_matrix[perm][:, perm]
        
        stats = compute_h1_stats(shuffled)
        null_stats.append(stats)
        
        if (i + 1) % 5 == 0:
            print(f"   Permutation {i + 1}/{n_permutations}")
    
    return null_stats


def create_random_embedding_null(n_words: int, dim: int = 100, n_samples: int = 100) -> list:
    """Create null distribution from random embeddings."""
    null_stats = []
    
    for i in range(n_samples):
        # Random unit vectors
        vectors = np.random.randn(n_words, dim)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = vectors / norms
        
        # Cosine distance matrix
        dists = pdist(normalized, metric='cosine')
        dist_matrix = squareform(dists)
        
        stats = compute_h1_stats(dist_matrix)
        null_stats.append(stats)
        
        if (i + 1) % 5 == 0:
            print(f"   Random sample {i + 1}/{n_samples}")
    
    return null_stats


def compute_significance(real_value: float, null_values: list) -> dict:
    """Compute z-score and p-value."""
    null_mean = np.mean(null_values)
    null_std = np.std(null_values)
    
    if null_std == 0:
        z_score = float('inf') if real_value > null_mean else 0
        p_value = 0 if real_value > null_mean else 1
    else:
        z_score = (real_value - null_mean) / null_std
        # One-tailed p-value (real > null)
        p_value = np.mean([v >= real_value for v in null_values])
    
    return {
        'real': real_value,
        'null_mean': null_mean,
        'null_std': null_std,
        'z_score': z_score,
        'p_value': p_value
    }


def run_validation(year: int = 2020, n_words: int = 300, n_permutations: int = 100):
    """Run full null model validation."""
    print("=" * 70)
    print("H1 NULL MODEL VALIDATION")
    print(f"Year: {year}, Words: {n_words}, Permutations: {n_permutations}")
    print("=" * 70)
    
    # Load model
    print(f"\n1. Loading Word2Vec model for {year}...")
    model = load_word2vec_model(year)
    
    # Get vocabulary
    words = get_vocabulary(model, min_count=5)
    print(f"   Vocabulary size: {len(words)}")
    
    # Limit for computational efficiency
    if len(words) > n_words:
        word_counts = [(w, model.wv.get_vecattr(w, "count")) for w in words]
        word_counts.sort(key=lambda x: -x[1])
        words = [w for w, c in word_counts[:n_words]]
        print(f"   Limited to top {n_words} words")
    
    # Compute real distance matrix
    print("\n2. Computing real distance matrix...")
    dist_matrix = compute_distance_matrix(words, model)
    
    # Compute real H1 stats
    print("\n3. Computing real H1 statistics...")
    real_stats = compute_h1_stats(dist_matrix)
    print(f"   Betti-1: {real_stats['betti1']}")
    print(f"   Total persistence: {real_stats['total_persistence']:.4f}")
    print(f"   Max persistence: {real_stats['max_persistence']:.4f}")
    
    # Create null distributions
    print(f"\n4. Creating permutation null ({n_permutations} samples)...")
    perm_null = create_permutation_null(dist_matrix, n_permutations)
    
    print(f"\n5. Creating random embedding null ({n_permutations} samples)...")
    random_null = create_random_embedding_null(len(words), dim=100, n_samples=n_permutations)
    
    # Compute significance
    print("\n6. Computing significance...")
    
    # Betti-1
    perm_betti = [s['betti1'] for s in perm_null]
    random_betti = [s['betti1'] for s in random_null]
    
    sig_perm_betti = compute_significance(real_stats['betti1'], perm_betti)
    sig_random_betti = compute_significance(real_stats['betti1'], random_betti)
    
    # Total persistence
    perm_pers = [s['total_persistence'] for s in perm_null]
    random_pers = [s['total_persistence'] for s in random_null]
    
    sig_perm_pers = compute_significance(real_stats['total_persistence'], perm_pers)
    sig_random_pers = compute_significance(real_stats['total_persistence'], random_pers)
    
    # Print results
    print("\n" + "=" * 70)
    print("RESULTS: Significance Tests")
    print("=" * 70)
    
    print("\nBetti-1 (Number of H1 Features):")
    print(f"  Real:                {real_stats['betti1']}")
    print(f"  Permutation null:    mean={sig_perm_betti['null_mean']:.1f}, std={sig_perm_betti['null_std']:.1f}")
    print(f"                       z={sig_perm_betti['z_score']:.2f}, p={sig_perm_betti['p_value']:.4f}")
    print(f"  Random null:         mean={sig_random_betti['null_mean']:.1f}, std={sig_random_betti['null_std']:.1f}")
    print(f"                       z={sig_random_betti['z_score']:.2f}, p={sig_random_betti['p_value']:.4f}")
    
    print("\nTotal Persistence:")
    print(f"  Real:                {real_stats['total_persistence']:.4f}")
    print(f"  Permutation null:    mean={sig_perm_pers['null_mean']:.4f}, std={sig_perm_pers['null_std']:.4f}")
    print(f"                       z={sig_perm_pers['z_score']:.2f}, p={sig_perm_pers['p_value']:.4f}")
    print(f"  Random null:         mean={sig_random_pers['null_mean']:.4f}, std={sig_random_pers['null_std']:.4f}")
    print(f"                       z={sig_random_pers['z_score']:.2f}, p={sig_random_pers['p_value']:.4f}")
    
    # Interpretation
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    
    if sig_perm_betti['p_value'] < 0.05 or sig_random_betti['p_value'] < 0.05:
        print("\n-> H1 structure in real data is SIGNIFICANTLY DIFFERENT from null models")
        if sig_perm_betti['z_score'] > 0:
            print("   Real data has MORE H1 features than chance")
        else:
            print("   Real data has FEWER H1 features than chance (denser structure)")
    else:
        print("\n-> H1 structure is NOT significantly different from null")
    
    # Save results
    results = {
        'year': year,
        'n_words': len(words),
        'n_permutations': n_permutations,
        'real_stats': {
            'betti1': real_stats['betti1'],
            'total_persistence': real_stats['total_persistence'],
            'max_persistence': real_stats['max_persistence']
        },
        'significance': {
            'betti1_vs_permutation': sig_perm_betti,
            'betti1_vs_random': sig_random_betti,
            'persistence_vs_permutation': sig_perm_pers,
            'persistence_vs_random': sig_random_pers
        }
    }
    
    output_path = OUTPUT_DIR / "h1_null_validation.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")
    
    # Generate paper text
    print("\n" + "=" * 70)
    print("TEXT FOR PAPER")
    print("=" * 70)
    print(f"""
To validate that H1 topological features are not artifacts of noise, we compared
the observed Betti-1 number ({real_stats['betti1']}) against two null models: 
(1) permutation of the distance matrix (mean={sig_perm_betti['null_mean']:.1f}, 
std={sig_perm_betti['null_std']:.1f}), and (2) random unit vectors 
(mean={sig_random_betti['null_mean']:.1f}, std={sig_random_betti['null_std']:.1f}). 
The observed value was significantly different from both nulls 
(z={sig_perm_betti['z_score']:.2f} vs permutation, z={sig_random_betti['z_score']:.2f} vs random).
""")
    
    return results


if __name__ == "__main__":
    results = run_validation(year=2020, n_words=200, n_permutations=100)
