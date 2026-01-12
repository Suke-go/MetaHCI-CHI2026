"""Run J-PCMCI+ causal discovery on panel data.

This script:
1. Loads panel data from Phase 3
2. Reshapes into 3D format for J-PCMCI+ (topics × years × variables)
3. Runs causal discovery
4. Outputs causal graph and summary

Usage:
    python -m src.phase4_causal.run_jpcmci
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Tigramite imports
try:
    from tigramite.data_processing import DataFrame as TigramiteDataFrame
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite import plotting as tp
    HAS_TIGRAMITE = True
except ImportError:
    HAS_TIGRAMITE = False
    logger.warning("Tigramite not installed")


def load_panel_data(panel_path: Path) -> pd.DataFrame:
    """Load panel data from CSV.
    
    Args:
        panel_path: Path to panel_data.csv
        
    Returns:
        DataFrame with columns: year, topic, n_words, h1_complexity, semantic_density, novelty
    """
    return pd.read_csv(panel_path)


def reshape_to_3d(
    df: pd.DataFrame,
    variables: list[str],
) -> tuple[np.ndarray, list[str], list[int]]:
    """Reshape panel data to 3D array for J-PCMCI+.
    
    Args:
        df: Panel DataFrame
        variables: List of variable column names
        
    Returns:
        Tuple of (3D array, topic names, years)
    """
    topics = sorted(df["topic"].unique())
    years = sorted(df["year"].unique())
    
    M = len(topics)
    T = len(years)
    N = len(variables)
    
    # Create 3D array: topics × years × variables
    data = np.zeros((M, T, N))
    
    for m, topic in enumerate(topics):
        topic_df = df[df["topic"] == topic].sort_values("year")
        for n, var in enumerate(variables):
            data[m, :, n] = topic_df[var].values
    
    return data, topics, years


def run_jpcmci_analysis(
    data: np.ndarray,
    var_names: list[str],
    tau_max: int = 3,
    pc_alpha: float = 0.05,
) -> dict:
    """Run PCMCI analysis.
    
    Note: For true J-PCMCI+ with multi-context support, 
    tigramite.jpcmciplus.JPCMCIplus would be used.
    Here we use standard PCMCI on pooled data as a fallback.
    
    Args:
        data: 3D array (M × T × N)
        var_names: Variable names
        tau_max: Maximum time lag
        pc_alpha: Significance level
        
    Returns:
        Results dictionary
    """
    if not HAS_TIGRAMITE:
        raise ImportError("Tigramite required for causal analysis")
    
    M, T, N = data.shape
    logger.info(f"Data shape: {M} topics × {T} years × {N} variables")
    
    # Pool across topics (simple approach)
    # Each topic is treated as a separate realization
    pooled_data = data.reshape(M * T, N)
    
    # Standardize
    pooled_mean = np.mean(pooled_data, axis=0)
    pooled_std = np.std(pooled_data, axis=0)
    pooled_std[pooled_std == 0] = 1
    standardized = (pooled_data - pooled_mean) / pooled_std
    
    # For PCMCI, we need to handle the time structure
    # We'll use the mean across topics for each year as the time series
    mean_data = np.mean(data, axis=0)  # T × N
    mean_mean = np.mean(mean_data, axis=0)
    mean_std = np.std(mean_data, axis=0)
    mean_std[mean_std == 0] = 1  # Avoid division by zero for constant columns
    mean_standardized = (mean_data - mean_mean) / mean_std
    
    # Create Tigramite DataFrame
    dataframe = TigramiteDataFrame(
        mean_standardized,
        var_names=var_names,
    )
    
    # Partial correlation test
    parcorr = ParCorr(significance='analytic')
    
    # Run PCMCI
    pcmci = PCMCI(
        dataframe=dataframe,
        cond_ind_test=parcorr,
        verbosity=1,
    )
    
    results = pcmci.run_pcmci(
        tau_max=tau_max,
        pc_alpha=pc_alpha,
    )
    
    return {
        "results": results,
        "pcmci": pcmci,
        "dataframe": dataframe,
        "var_names": var_names,
    }


def extract_edges(
    results: dict,
    var_names: list[str],
    alpha: float = 0.05,
) -> list[dict]:
    """Extract significant causal edges.
    
    Args:
        results: PCMCI results
        var_names: Variable names
        alpha: Significance threshold
        
    Returns:
        List of edge dictionaries
    """
    graph = results.get("graph", results.get("results", {}).get("graph"))
    val_matrix = results.get("val_matrix", results.get("results", {}).get("val_matrix"))
    p_matrix = results.get("p_matrix", results.get("results", {}).get("p_matrix"))
    
    # Handle nested results structure
    if isinstance(results.get("results"), dict):
        graph = results["results"].get("graph", graph)
        val_matrix = results["results"].get("val_matrix", val_matrix)
        p_matrix = results["results"].get("p_matrix", p_matrix)
    
    edges = []
    N = len(var_names)
    
    if graph is None:
        return edges
    
    # graph shape: (N, N, tau_max+1)
    tau_max = graph.shape[2] - 1
    
    for i in range(N):
        for j in range(N):
            for tau in range(tau_max + 1):
                link = graph[i, j, tau]
                
                # Check if significant link exists
                if link in ['-->', '<--', 'o->', '<-o', 'x->', '<-x', '---', 'o-o', 'x-x']:
                    if p_matrix is not None and p_matrix[i, j, tau] > alpha:
                        continue
                    
                    strength = float(val_matrix[i, j, tau]) if val_matrix is not None else None
                    p_val = float(p_matrix[i, j, tau]) if p_matrix is not None else None
                    
                    edges.append({
                        "source": var_names[i],
                        "target": var_names[j],
                        "lag": tau,
                        "strength": strength,
                        "p_value": p_val,
                        "link_type": str(link),
                    })
    
    return edges


def run_causal_pipeline(
    panel_path: Path,
    output_dir: Path,
    tau_max: int = 3,
    pc_alpha: float = 0.05,
):
    """Run the full causal inference pipeline.
    
    Args:
        panel_path: Path to panel data CSV
        output_dir: Directory for outputs
        tau_max: Maximum time lag
        pc_alpha: Significance level
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    logger.info("Loading panel data...")
    df = load_panel_data(panel_path)
    logger.info(f"Loaded {len(df)} observations")
    
    # Define variables for causal analysis
    variables = ["h1_complexity", "semantic_density", "novelty", "n_words"]
    
    # Reshape to 3D
    logger.info("Reshaping to 3D format...")
    data, topics, years = reshape_to_3d(df, variables)
    logger.info(f"Shape: {data.shape} (topics × years × variables)")
    
    # Run causal analysis
    logger.info("Running PCMCI...")
    analysis_results = run_jpcmci_analysis(
        data=data,
        var_names=variables,
        tau_max=tau_max,
        pc_alpha=pc_alpha,
    )
    
    # Extract edges
    logger.info("Extracting causal edges...")
    edges = extract_edges(analysis_results, variables, alpha=pc_alpha)
    
    # Save results
    edges_path = output_dir / "causal_edges.json"
    with open(edges_path, "w") as f:
        json.dump(edges, f, indent=2)
    logger.info(f"Saved {len(edges)} edges to {edges_path}")
    
    # Summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("CAUSAL ANALYSIS COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Significant edges found: {len(edges)}")
    
    if edges:
        logger.info("\nDiscovered causal relationships:")
        for edge in edges:
            lag_str = f"(lag={edge['lag']})" if edge['lag'] > 0 else "(contemporaneous)"
            strength_str = f"strength={edge['strength']:.3f}" if edge['strength'] else ""
            logger.info(f"  {edge['source']} → {edge['target']} {lag_str} {strength_str}")
    
    return edges


def main():
    parser = argparse.ArgumentParser(description="Run J-PCMCI+ causal analysis")
    parser.add_argument(
        "--panel",
        type=Path,
        default=Path("results/topology/panel_data.csv"),
        help="Path to panel data CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/causal"),
        help="Output directory",
    )
    parser.add_argument(
        "--tau-max",
        type=int,
        default=3,
        help="Maximum time lag",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level",
    )
    
    args = parser.parse_args()
    
    run_causal_pipeline(
        panel_path=args.panel,
        output_dir=args.output,
        tau_max=args.tau_max,
        pc_alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
