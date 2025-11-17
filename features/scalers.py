"""
Feature scaling for cross-sectional momentum strategy.

Implements per-ETF standardization for continuous features.
Binary flags are not scaled.
Macro features are standardized globally across the training period.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import pickle
from pathlib import Path


class FeatureScaler:
    """Feature scaler with per-ETF and global scaling."""

    def __init__(self, binary_features: List[str] = None):
        """
        Initialize scaler.

        Args:
            binary_features: List of binary feature names that should not be scaled
        """
        self.binary_features = binary_features or [
            'is_equity', 'is_bond', 'is_real_asset', 'is_sector',
            'crash_flag', 'meltup_flag', 'high_vol', 'low_vol'
        ]

        self.macro_features = [
            'vix_level', 'vix_z_1y', 'yc_slope', 'short_rate', 'credit_proxy_20'
        ]

        # Storage for fit parameters
        self.per_etf_means = {}
        self.per_etf_stds = {}
        self.macro_means = {}
        self.macro_stds = {}
        self.continuous_features = []

    def fit(self, features: pd.DataFrame) -> 'FeatureScaler':
        """
        Fit scaler on training data.

        Args:
            features: Features DataFrame with MultiIndex (date, etf)

        Returns:
            Self
        """
        print("[Scaler] Fitting scaler on training data...")

        # Identify continuous features (exclude binary)
        all_features = features.columns.tolist()
        self.continuous_features = [f for f in all_features if f not in self.binary_features]

        # Separate per-ETF and macro features
        per_etf_features = [f for f in self.continuous_features if f not in self.macro_features]
        macro_features_cont = [f for f in self.continuous_features if f in self.macro_features]

        # Fit per-ETF scalers
        if per_etf_features:
            print(f"  Fitting per-ETF scalers for {len(per_etf_features)} features...")

            for etf in features.index.get_level_values('etf').unique():
                etf_data = features.xs(etf, level='etf')[per_etf_features]

                means = etf_data.mean()
                stds = etf_data.std()

                # Replace zero stds with 1 to avoid division by zero
                stds = stds.replace(0, 1)

                self.per_etf_means[etf] = means
                self.per_etf_stds[etf] = stds

        # Fit global macro scalers
        if macro_features_cont:
            print(f"  Fitting global scalers for {len(macro_features_cont)} macro features...")

            # Extract unique dates
            date_level_data = features.groupby(level='date')[macro_features_cont].first()

            self.macro_means = date_level_data.mean()
            self.macro_stds = date_level_data.std()

            # Replace zero stds with 1
            self.macro_stds = self.macro_stds.replace(0, 1)

        print(f"[Scaler] Fit complete. Scaled {len(per_etf_features)} per-ETF + {len(macro_features_cont)} macro features")

        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features using fitted parameters.

        Args:
            features: Features DataFrame with MultiIndex (date, etf)

        Returns:
            Scaled features DataFrame
        """
        features_scaled = features.copy()

        # Identify feature types
        per_etf_features = [f for f in self.continuous_features if f not in self.macro_features]
        macro_features_cont = [f for f in self.continuous_features if f in self.macro_features]

        # Scale per-ETF features
        if per_etf_features:
            for etf in features.index.get_level_values('etf').unique():
                if etf not in self.per_etf_means:
                    continue

                etf_mask = features.index.get_level_values('etf') == etf

                for feat in per_etf_features:
                    if feat in features.columns:
                        mean = self.per_etf_means[etf][feat]
                        std = self.per_etf_stds[etf][feat]

                        features_scaled.loc[etf_mask, feat] = (
                            (features.loc[etf_mask, feat] - mean) / std
                        )

        # Scale macro features (same for all ETFs)
        if macro_features_cont:
            for feat in macro_features_cont:
                if feat in features.columns:
                    mean = self.macro_means[feat]
                    std = self.macro_stds[feat]

                    features_scaled[feat] = (features[feat] - mean) / std

        return features_scaled

    def fit_transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step.

        Args:
            features: Features DataFrame with MultiIndex (date, etf)

        Returns:
            Scaled features DataFrame
        """
        self.fit(features)
        return self.transform(features)

    def save(self, path: Path):
        """Save scaler to disk."""
        with open(path, 'wb') as f:
            pickle.dump({
                'binary_features': self.binary_features,
                'macro_features': self.macro_features,
                'per_etf_means': self.per_etf_means,
                'per_etf_stds': self.per_etf_stds,
                'macro_means': self.macro_means,
                'macro_stds': self.macro_stds,
                'continuous_features': self.continuous_features
            }, f)

    @classmethod
    def load(cls, path: Path) -> 'FeatureScaler':
        """Load scaler from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)

        scaler = cls(binary_features=data['binary_features'])
        scaler.macro_features = data['macro_features']
        scaler.per_etf_means = data['per_etf_means']
        scaler.per_etf_stds = data['per_etf_stds']
        scaler.macro_means = data['macro_means']
        scaler.macro_stds = data['macro_stds']
        scaler.continuous_features = data['continuous_features']

        return scaler
