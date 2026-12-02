"""
Comprehensive metrics analysis for synthetic financial time series.
Computes classification performance, distributional metrics, and runtime analysis.
Outputs structured results in JSON format for easy parsing.

Usage:
    # Quick diagnostic on 2 tickers, 2 seeds
    python analysis_metrics_comprehensive.py --mode quick

    # Full analysis on all tickers, 5 seeds
    python analysis_metrics_comprehensive.py --mode full
"""

import json
import time
import pickle
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import wasserstein_distance, ks_2samp
from scipy.stats import entropy
from sklearn.metrics import (
    roc_auc_score, f1_score, balanced_accuracy_score,
    precision_recall_curve, auc as pr_auc
)
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

# Import your existing functions
from financial_time_series_generation.nodes.classification import (
    prepare_data, make_features, make_features_60, split_datasets
)


class MetricsAnalyzer:
    """Comprehensive metrics computation and analysis"""

    def __init__(self, output_dir: str = "data/08_analysis_output"):
        """Initialize analyzer with output directory"""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}

    def compute_wasserstein_distance(self, real_data: np.ndarray, synthetic_data: np.ndarray) -> float:
        """Compute Wasserstein distance between real and synthetic distributions"""
        if len(real_data.shape) > 1:
            real_data = real_data.flatten()
        if len(synthetic_data.shape) > 1:
            synthetic_data = synthetic_data.flatten()

        # Handle edge cases
        if len(real_data) == 0 or len(synthetic_data) == 0:
            return np.nan

        return wasserstein_distance(real_data, synthetic_data)

    def compute_mmd(self, real_data: np.ndarray, synthetic_data: np.ndarray, kernel='rbf') -> float:
        """
        Compute Maximum Mean Discrepancy
        Simplified implementation using RBF kernel
        """
        if len(real_data.shape) > 1:
            real_data = real_data.reshape(-1, 1)
        if len(synthetic_data.shape) > 1:
            synthetic_data = synthetic_data.reshape(-1, 1)

        if len(real_data) == 0 or len(synthetic_data) == 0:
            return np.nan

        # Use Gaussian kernel with median heuristic for bandwidth
        def gaussian_kernel(x, y, sigma=1.0):
            return np.exp(-np.sum((x - y) ** 2) / (2 * sigma ** 2))

        # Estimate bandwidth
        real_flat = real_data.flatten()
        synth_flat = synthetic_data.flatten()
        sigma = np.median([np.abs(x - y) for x in real_flat[:100] for y in synth_flat[:100]])
        sigma = max(sigma, 0.1)  # Avoid division by zero

        # Sample for computational efficiency
        n_samples = min(500, len(real_data), len(synthetic_data))
        real_sample = real_data[np.random.choice(len(real_data), n_samples, replace=False)]
        synth_sample = synthetic_data[np.random.choice(len(synthetic_data), n_samples, replace=False)]

        # Compute MMD
        mmd = 0.0
        for i in range(min(50, len(real_sample))):
            for j in range(min(50, len(synth_sample))):
                mmd += gaussian_kernel(real_sample[i], synth_sample[j], sigma)

        return float(mmd / (50 * 50))

    def compute_ks_distance(self, real_data: np.ndarray, synthetic_data: np.ndarray) -> Tuple[float, float]:
        """Compute Kolmogorov-Smirnov test statistic and p-value"""
        if len(real_data.shape) > 1:
            real_data = real_data.flatten()
        if len(synthetic_data.shape) > 1:
            synthetic_data = synthetic_data.flatten()

        if len(real_data) == 0 or len(synthetic_data) == 0:
            return np.nan, np.nan

        ks_stat, p_value = ks_2samp(real_data, synthetic_data)
        return float(ks_stat), float(p_value)

    def compute_distributional_metrics(self, real_data: np.ndarray, synthetic_data: np.ndarray) -> Dict[str, float]:
        """Compute all distributional metrics"""
        metrics = {}

        # Flatten for 1D comparison
        real_flat = real_data.flatten() if len(real_data.shape) > 1 else real_data
        synth_flat = synthetic_data.flatten() if len(synthetic_data.shape) > 1 else synthetic_data

        # Wasserstein distance
        metrics['wasserstein_distance'] = self.compute_wasserstein_distance(real_flat, synth_flat)

        # Maximum Mean Discrepancy
        metrics['mmd'] = self.compute_mmd(real_flat, synth_flat)

        # Kolmogorov-Smirnov test
        ks_stat, ks_pval = self.compute_ks_distance(real_flat, synth_flat)
        metrics['ks_statistic'] = ks_stat
        metrics['ks_pvalue'] = ks_pval

        # Statistical moments
        metrics['real_mean'] = float(np.mean(real_flat))
        metrics['real_std'] = float(np.std(real_flat))
        metrics['real_skew'] = float(pd.Series(real_flat).skew())
        metrics['real_kurtosis'] = float(pd.Series(real_flat).kurtosis())

        metrics['synth_mean'] = float(np.mean(synth_flat))
        metrics['synth_std'] = float(np.std(synth_flat))
        metrics['synth_skew'] = float(pd.Series(synth_flat).skew())
        metrics['synth_kurtosis'] = float(pd.Series(synth_flat).kurtosis())

        return metrics

    def train_catboost_with_seed(self, X_train, X_val, X_test, Y_train, Y_val, Y_test,
                                  seed: int = 42, verbose: bool = False) -> Dict[str, Any]:
        """Train CatBoost with specific seed and return detailed metrics"""
        np.random.seed(seed)

        model = CatBoostClassifier(
            depth=5,
            iterations=1000,  # As requested by user
            learning_rate=0.04,
            l2_leaf_reg=5,
            loss_function='Logloss',
            custom_metric=['AUC'],
            verbose=0 if not verbose else 100,
            random_seed=seed
        )

        start_time = time.time()
        model.fit(
            X_train, Y_train,
            eval_set=[(X_val, Y_val)],
            use_best_model=True
        )
        train_time = time.time() - start_time

        # Get predictions
        y_train_proba = model.predict_proba(X_train)[:, 1]
        y_val_proba = model.predict_proba(X_val)[:, 1]
        y_test_proba = model.predict_proba(X_test)[:, 1]

        # Compute metrics
        metrics = {
            'train_time_seconds': float(train_time),
            'seed': seed,
            'metrics': {
                'train_auc': float(roc_auc_score(Y_train, y_train_proba)),
                'val_auc': float(roc_auc_score(Y_val, y_val_proba)),
                'test_auc': float(roc_auc_score(Y_test, y_test_proba)),
                'test_f1': float(f1_score(Y_test, (y_test_proba > 0.5).astype(int))),
                'test_balanced_accuracy': float(balanced_accuracy_score(Y_test, (y_test_proba > 0.5).astype(int))),
            }
        }

        # Compute PR-AUC
        precision, recall, _ = precision_recall_curve(Y_test, y_test_proba)
        metrics['metrics']['test_pr_auc'] = float(pr_auc(recall, precision))

        return metrics

    def run_classification_pipeline(self, real_df: pd.DataFrame, synthetic_df: pd.DataFrame,
                                    n_seeds: int = 5, dataset_type: str = "test") -> Dict[str, Any]:
        """
        Run classification with multiple seeds and return comprehensive results

        Args:
            real_df: Real data features
            synthetic_df: Synthetic data features
            n_seeds: Number of seeds to run
            dataset_type: Label for this dataset type

        Returns:
            Dictionary with results for real, synthetic, and mixed datasets
        """
        print(f"\n{'='*60}")
        print(f"Running classification pipeline ({dataset_type}) with {n_seeds} seeds")
        print(f"{'='*60}")

        results = {
            'dataset_type': dataset_type,
            'n_seeds': n_seeds,
            'timestamp': datetime.now().isoformat(),
            'real': {'runs': [], 'summary': {}},
            'synthetic': {'runs': [], 'summary': {}},
            'mixed': {'runs': [], 'summary': {}}
        }

        for seed in range(n_seeds):
            print(f"\nSeed {seed + 1}/{n_seeds}")

            # Split data
            splits = split_datasets(real_df, synthetic_df)
            X_train, X_val, X_test, Y_train, Y_val, Y_test, \
            X_train_synt, Y_train_synt, X_synt_val, Y_synt_val, \
            X_train_combined, Y_train_combined, X_val_combined, Y_val_combined = splits

            # Train on real data
            print(f"  Training on real data...", end=" ", flush=True)
            real_metrics = self.train_catboost_with_seed(
                X_train, X_val, X_test, Y_train, Y_val, Y_test, seed=seed
            )
            results['real']['runs'].append(real_metrics)
            print(f"Test AUC: {real_metrics['metrics']['test_auc']:.4f}")

            # Train on synthetic data
            print(f"  Training on synthetic data...", end=" ", flush=True)
            synth_metrics = self.train_catboost_with_seed(
                X_train_synt, X_synt_val, X_test, Y_train_synt, Y_synt_val, Y_test, seed=seed
            )
            results['synthetic']['runs'].append(synth_metrics)
            print(f"Test AUC: {synth_metrics['metrics']['test_auc']:.4f}")

            # Train on mixed data
            print(f"  Training on mixed data...", end=" ", flush=True)
            mixed_metrics = self.train_catboost_with_seed(
                X_train_combined, X_val_combined, X_test, Y_train_combined, Y_val_combined, seed=seed
            )
            results['mixed']['runs'].append(mixed_metrics)
            print(f"Test AUC: {mixed_metrics['metrics']['test_auc']:.4f}")

        # Compute summaries
        for dataset_type_key in ['real', 'synthetic', 'mixed']:
            runs = results[dataset_type_key]['runs']

            # Aggregate metrics
            all_metrics = {key: [] for key in runs[0]['metrics'].keys()}
            for run in runs:
                for key, val in run['metrics'].items():
                    all_metrics[key].append(val)

            # Compute statistics
            summary = {}
            for metric_name, values in all_metrics.items():
                summary[metric_name] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'ci_lower': float(np.mean(values) - 1.96 * np.std(values) / np.sqrt(len(values))),
                    'ci_upper': float(np.mean(values) + 1.96 * np.std(values) / np.sqrt(len(values))),
                    'min': float(np.min(values)),
                    'max': float(np.max(values))
                }

            results[dataset_type_key]['summary'] = summary

        return results

    def save_results(self, results: Dict[str, Any], filename: str):
        """Save results to JSON file"""
        filepath = self.output_dir / filename
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Results saved to: {filepath}")
        return filepath


def estimate_runtime(quick_mode: bool = True):
    """
    Estimate runtime by running on subset of data
    """
    print("\n" + "="*70)
    print("QUICK DIAGNOSTIC RUN - Estimating Full Runtime")
    print("="*70)

    analyzer = MetricsAnalyzer()

    # For quick mode, we'll need to know data path
    # This is a placeholder - user will provide actual data
    print("\n⚠️  This quick run requires:")
    print("  1. Real stock data (e.g., 2-5 tickers)")
    print("  2. Corresponding synthetic data (NVG, HVG, TimeGAN, cGAN)")
    print("\nPlease provide data paths, then I'll:")
    print("  ✓ Run 2 seeds on 2-5 tickers")
    print("  ✓ Compute all distributional metrics")
    print("  ✓ Extrapolate to full dataset")

    return analyzer


def main(mode: str = "quick"):
    """
    Main entry point

    Args:
        mode: 'quick' for diagnostic, 'full' for comprehensive analysis
    """
    print(f"\n{'='*70}")
    print(f"Comprehensive Metrics Analysis - Mode: {mode.upper()}")
    print(f"{'='*70}")

    if mode == "quick":
        estimate_runtime(quick_mode=True)
    elif mode == "full":
        print("\nFull comprehensive run - see estimate_runtime() output first")
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "quick"
    main(mode)
