"""J-PCMCI+ causal discovery for panel data.

Implements Joint PCMCI+ for discovering causal relationships across
multiple topic clusters (contexts) with shared causal structure.

Key features:
- 3D panel data input (M topics × T years × N variables)
- node_classification for system vs context variables
- Rolling backtest validation
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Conditional imports for Tigramite
try:
    from tigramite.data_processing import DataFrame as TigramiteDataFrame
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.parcorr import ParCorr
    HAS_TIGRAMITE = True
    
    # Try to import J-PCMCI+ (newer Tigramite versions)
    try:
        from tigramite.jpcmciplus import JPCMCIplus
        HAS_JPCMCI = True
    except ImportError:
        HAS_JPCMCI = False
        logger.warning("JPCMCIplus not available. Using standard PCMCI.")
        
except ImportError:
    HAS_TIGRAMITE = False
    HAS_JPCMCI = False
    logger.warning("Tigramite not installed. Causal inference will be unavailable.")


class CausalAnalyzer:
    """Causal discovery and validation for panel time series data."""
    
    def __init__(
        self,
        tau_max: int = 3,
        pc_alpha: float = 0.05,
        use_jpcmci: bool = True,
    ):
        """Initialize causal analyzer.
        
        Args:
            tau_max: Maximum time lag to consider
            pc_alpha: Significance level for conditional independence tests
            use_jpcmci: Use J-PCMCI+ for multi-context analysis
        """
        if not HAS_TIGRAMITE:
            raise ImportError("Tigramite is required for causal analysis")
            
        self.tau_max = tau_max
        self.pc_alpha = pc_alpha
        self.use_jpcmci = use_jpcmci and HAS_JPCMCI
        
    def prepare_panel_data(
        self,
        data: np.ndarray,
        var_names: list[str],
        topic_names: Optional[list[str]] = None,
    ) -> TigramiteDataFrame:
        """Prepare panel data for J-PCMCI+.
        
        Args:
            data: 3D array of shape (M topics, T years, N variables)
            var_names: Names of variables (length N)
            topic_names: Names of topics (length M)
            
        Returns:
            Tigramite DataFrame configured for multi-context analysis
        """
        M, T, N = data.shape
        
        if len(var_names) != N:
            raise ValueError(f"var_names length ({len(var_names)}) != N ({N})")
            
        logger.info(f"Preparing panel data: {M} topics × {T} years × {N} variables")
        
        # For J-PCMCI+, data should be 3D array
        if self.use_jpcmci:
            dataframe = TigramiteDataFrame(
                data,
                analysis_mode='multiple',
                var_names=var_names,
            )
        else:
            # For standard PCMCI, stack contexts and use masking
            # This is a fallback if J-PCMCI+ is not available
            stacked = data.reshape(M * T, N)
            dataframe = TigramiteDataFrame(
                stacked,
                var_names=var_names,
            )
            
        return dataframe
    
    def run_causal_discovery(
        self,
        dataframe: TigramiteDataFrame,
        node_classification: Optional[dict] = None,
    ) -> dict:
        """Run causal discovery algorithm.
        
        Args:
            dataframe: Prepared Tigramite DataFrame
            node_classification: Dict mapping variable index to role
                                ('system', 'context', 'dummy')
                                
        Returns:
            Results dictionary with 'graph', 'val_matrix', 'p_matrix'
        """
        # Independence test (Partial Correlation for linear relationships)
        cond_ind_test = ParCorr(significance='analytic')
        
        if self.use_jpcmci:
            logger.info("Running J-PCMCI+ for joint causal discovery")
            
            jpcmci = JPCMCIplus(
                dataframe=dataframe,
                cond_ind_test=cond_ind_test,
                node_classification=node_classification,
            )
            
            results = jpcmci.run_pcmciplus(
                tau_min=0,
                tau_max=self.tau_max,
                pc_alpha=self.pc_alpha,
            )
        else:
            logger.info("Running standard PCMCI")
            
            pcmci = PCMCI(
                dataframe=dataframe,
                cond_ind_test=cond_ind_test,
            )
            
            results = pcmci.run_pcmci(
                tau_max=self.tau_max,
                pc_alpha=self.pc_alpha,
            )
            
        return results
    
    def extract_significant_edges(
        self,
        results: dict,
        var_names: list[str],
        alpha: float = 0.05,
    ) -> list[dict]:
        """Extract significant causal edges from results.
        
        Args:
            results: Results from run_causal_discovery
            var_names: Variable names
            alpha: Significance threshold
            
        Returns:
            List of edge dictionaries with source, target, lag, strength
        """
        graph = results.get('graph')
        val_matrix = results.get('val_matrix')
        p_matrix = results.get('p_matrix')
        
        if graph is None:
            return []
            
        edges = []
        N = len(var_names)
        
        for i in range(N):
            for j in range(N):
                for tau in range(self.tau_max + 1):
                    # Check if edge exists in graph
                    if graph[i, j, tau] != '':
                        # Check significance
                        if p_matrix is not None:
                            p_val = p_matrix[i, j, tau]
                            if p_val > alpha:
                                continue
                                
                        strength = val_matrix[i, j, tau] if val_matrix is not None else None
                        
                        edges.append({
                            'source': var_names[i],
                            'target': var_names[j],
                            'lag': tau,
                            'strength': float(strength) if strength else None,
                            'p_value': float(p_val) if p_matrix is not None else None,
                            'link_type': graph[i, j, tau],
                        })
                        
        return edges


class RollingBacktest:
    """Rolling window validation for causal models."""
    
    def __init__(
        self,
        min_train_size: int = 15,
        window_type: str = 'expanding',  # 'expanding' or 'sliding'
        sliding_window_size: Optional[int] = None,
    ):
        """Initialize backtest configuration.
        
        Args:
            min_train_size: Minimum training window size
            window_type: 'expanding' (grow training) or 'sliding' (fixed size)
            sliding_window_size: Window size for sliding window
        """
        self.min_train_size = min_train_size
        self.window_type = window_type
        self.sliding_window_size = sliding_window_size or min_train_size
        
    def generate_splits(
        self,
        T: int,
        horizon: int = 1,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Generate train/test splits for rolling validation.
        
        Args:
            T: Total number of time points
            horizon: Prediction horizon
            
        Returns:
            List of (train_indices, test_indices) tuples
        """
        splits = []
        
        for test_start in range(self.min_train_size, T - horizon + 1):
            test_end = test_start + horizon
            
            if self.window_type == 'expanding':
                train_start = 0
            else:  # sliding
                train_start = max(0, test_start - self.sliding_window_size)
                
            train_idx = np.arange(train_start, test_start)
            test_idx = np.arange(test_start, test_end)
            
            splits.append((train_idx, test_idx))
            
        return splits
    
    def run_backtest(
        self,
        data: np.ndarray,
        var_names: list[str],
        analyzer: CausalAnalyzer,
        target_var: int = 0,
    ) -> pd.DataFrame:
        """Run rolling backtest.
        
        Args:
            data: 3D panel data (M × T × N)
            var_names: Variable names
            analyzer: CausalAnalyzer instance
            target_var: Index of target variable to predict
            
        Returns:
            DataFrame with backtest results
        """
        M, T, N = data.shape
        splits = self.generate_splits(T)
        
        results = []
        
        for fold, (train_idx, test_idx) in enumerate(splits):
            logger.info(f"Backtest fold {fold + 1}/{len(splits)}: "
                       f"train={train_idx[0]}-{train_idx[-1]}, "
                       f"test={test_idx[0]}-{test_idx[-1]}")
            
            # Extract training data
            train_data = data[:, train_idx, :]
            
            # Standardize WITHIN training fold only (no leakage)
            train_mean = np.mean(train_data, axis=(0, 1), keepdims=True)
            train_std = np.std(train_data, axis=(0, 1), keepdims=True)
            train_std[train_std == 0] = 1  # Avoid division by zero
            
            train_normalized = (train_data - train_mean) / train_std
            
            # Run causal discovery on training data
            dataframe = analyzer.prepare_panel_data(train_normalized, var_names)
            
            # ... (prediction and evaluation logic)
            
            results.append({
                'fold': fold,
                'train_start': int(train_idx[0]),
                'train_end': int(train_idx[-1]),
                'test_start': int(test_idx[0]),
                'test_end': int(test_idx[-1]),
            })
            
        return pd.DataFrame(results)
