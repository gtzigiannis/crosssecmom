"""
Elastic Net model for cross-sectional momentum strategy.

Uses sklearn ElasticNet with time-series cross-validation for hyperparameter selection.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
from typing import Dict, List, Tuple, Optional
import pickle
from pathlib import Path
import itertools


class ElasticNetPredictor:
    """Elastic Net predictor with time-series CV."""

    def __init__(
        self,
        l1_ratio_grid: List[float] = None,
        alpha_grid: List[float] = None,
        cv_splits: int = 5,
        max_iter: int = 10000,
        tol: float = 0.0001,
        random_state: int = 42
    ):
        """
        Initialize elastic net predictor.

        Args:
            l1_ratio_grid: Grid of l1_ratio values (0=ridge, 1=lasso)
            alpha_grid: Grid of alpha values (regularization strength)
            cv_splits: Number of time-series CV splits
            max_iter: Maximum iterations for fitting
            tol: Tolerance for optimization
            random_state: Random seed
        """
        self.l1_ratio_grid = l1_ratio_grid or [0.1, 0.5, 0.9]
        self.alpha_grid = alpha_grid or [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
        self.cv_splits = cv_splits
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        # Best model and parameters
        self.best_model = None
        self.best_params = None
        self.best_score = None
        self.feature_names = None
        self.cv_results = []

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> 'ElasticNetPredictor':
        """
        Fit elastic net with time-series CV hyperparameter selection.

        Args:
            X: Features DataFrame with (date, etf) MultiIndex
            y: Labels Series with (date, etf) MultiIndex

        Returns:
            Self
        """
        print("[ElasticNet] Fitting model with time-series CV...")

        # Store feature names
        self.feature_names = X.columns.tolist()

        # Align X and y
        common_idx = X.index.intersection(y.index)
        X_aligned = X.loc[common_idx]
        y_aligned = y.loc[common_idx]

        # Drop NaN
        valid_mask = ~(X_aligned.isna().any(axis=1) | y_aligned.isna())
        X_clean = X_aligned[valid_mask]
        y_clean = y_aligned[valid_mask]

        print(f"  Training samples: {len(X_clean)}")
        print(f"  Features: {len(self.feature_names)}")

        # Grid search with time-series CV
        best_score = np.inf
        best_params = None
        cv_results = []

        # Create time-series CV splitter
        # We need to extract unique dates for splitting
        dates = X_clean.index.get_level_values('date').unique().sort_values()
        n_dates = len(dates)

        if n_dates < self.cv_splits + 1:
            print(f"  [WARNING] Not enough dates ({n_dates}) for {self.cv_splits} CV splits. Using {max(2, n_dates-1)} splits.")
            cv_splits = max(2, n_dates - 1)
        else:
            cv_splits = self.cv_splits

        tscv = TimeSeriesSplit(n_splits=cv_splits)

        # Generate parameter combinations
        param_grid = list(itertools.product(self.l1_ratio_grid, self.alpha_grid))

        print(f"  Testing {len(param_grid)} parameter combinations with {cv_splits}-fold CV...")

        for l1_ratio, alpha in param_grid:
            cv_scores = []

            # Time-series CV on dates
            for train_idx, val_idx in tscv.split(dates):
                train_dates = dates[train_idx]
                val_dates = dates[val_idx]

                # Select samples for these dates
                X_train = X_clean[X_clean.index.get_level_values('date').isin(train_dates)]
                y_train = y_clean[y_clean.index.get_level_values('date').isin(train_dates)]
                X_val = X_clean[X_clean.index.get_level_values('date').isin(val_dates)]
                y_val = y_clean[y_clean.index.get_level_values('date').isin(val_dates)]

                if len(X_train) == 0 or len(X_val) == 0:
                    continue

                # Fit model
                model = ElasticNet(
                    alpha=alpha,
                    l1_ratio=l1_ratio,
                    max_iter=self.max_iter,
                    tol=self.tol,
                    random_state=self.random_state
                )

                try:
                    model.fit(X_train.values, y_train.values)
                    y_pred = model.predict(X_val.values)
                    mse = mean_squared_error(y_val.values, y_pred)
                    cv_scores.append(mse)
                except Exception as e:
                    print(f"    [WARNING] Failed to fit model with l1_ratio={l1_ratio}, alpha={alpha}: {e}")
                    cv_scores.append(np.inf)

            # Average CV score
            if cv_scores:
                avg_score = np.mean(cv_scores)
                cv_results.append({
                    'l1_ratio': l1_ratio,
                    'alpha': alpha,
                    'cv_mse': avg_score,
                    'cv_std': np.std(cv_scores)
                })

                # Track best
                if avg_score < best_score:
                    best_score = avg_score
                    best_params = {'l1_ratio': l1_ratio, 'alpha': alpha}

        self.cv_results = cv_results
        self.best_params = best_params
        self.best_score = best_score

        print(f"  Best params: l1_ratio={best_params['l1_ratio']}, alpha={best_params['alpha']}")
        print(f"  Best CV MSE: {best_score:.6f}")

        # Refit on full training data with best parameters
        print("  Refitting on full training data...")
        self.best_model = ElasticNet(
            alpha=best_params['alpha'],
            l1_ratio=best_params['l1_ratio'],
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state
        )

        self.best_model.fit(X_clean.values, y_clean.values)

        # Report non-zero coefficients
        n_nonzero = np.sum(self.best_model.coef_ != 0)
        print(f"  Non-zero coefficients: {n_nonzero} / {len(self.feature_names)}")

        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """
        Predict using fitted model.

        Args:
            X: Features DataFrame with (date, etf) MultiIndex

        Returns:
            Predictions Series with (date, etf) MultiIndex
        """
        if self.best_model is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        # Align features with training feature order
        X_aligned = X[self.feature_names]

        # Handle NaN - fill with 0 for prediction
        X_filled = X_aligned.fillna(0)

        # Predict
        predictions = self.best_model.predict(X_filled.values)

        # Return as Series with original index
        pred_series = pd.Series(predictions, index=X.index, name='predicted_alpha')

        return pred_series

    def get_feature_importance(self) -> pd.Series:
        """
        Get feature importance (absolute coefficients).

        Returns:
            Series of feature importances
        """
        if self.best_model is None:
            raise ValueError("Model not fitted yet.")

        importances = pd.Series(
            np.abs(self.best_model.coef_),
            index=self.feature_names,
            name='importance'
        ).sort_values(ascending=False)

        return importances

    def get_cv_results(self) -> pd.DataFrame:
        """Get CV results as DataFrame."""
        return pd.DataFrame(self.cv_results).sort_values('cv_mse')

    def save(self, path: Path):
        """Save model to disk."""
        with open(path, 'wb') as f:
            pickle.dump({
                'best_model': self.best_model,
                'best_params': self.best_params,
                'best_score': self.best_score,
                'feature_names': self.feature_names,
                'cv_results': self.cv_results
            }, f)

    @classmethod
    def load(cls, path: Path) -> 'ElasticNetPredictor':
        """Load model from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)

        model = cls()
        model.best_model = data['best_model']
        model.best_params = data['best_params']
        model.best_score = data['best_score']
        model.feature_names = data['feature_names']
        model.cv_results = data['cv_results']

        return model
