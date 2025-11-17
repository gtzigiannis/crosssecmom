"""
Walk-forward backtesting engine for cross-sectional momentum strategy.

Orchestrates:
1. Data loading
2. Feature engineering
3. Label computation
4. Model training (per window)
5. Portfolio construction (daily in test)
6. Performance tracking
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

from ..data.data_manager import CrossSecMomDataManager
from ..data.labels import compute_labels, get_training_labels
from ..features.feature_engineering import CrossSecMomFeatureEngineer
from ..features.scalers import FeatureScaler
from ..models.elastic_net_model import ElasticNetPredictor
from ..portfolio.k_of_n_allocator import KofNAllocator
from ..risk.risk_overrides import RiskOverrideManager
from ..portfolio.transaction_costs import apply_transaction_costs, calculate_trading_metrics


@dataclass
class WalkForwardWindow:
    """Configuration for a walk-forward window."""
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    window_id: int


class WalkForwardBacktest:
    """Walk-forward backtesting engine."""

    def __init__(
        self,
        config,
        verbose: bool = True
    ):
        """
        Initialize walk-forward backtest.

        Args:
            config: Configuration object
            verbose: Print progress
        """
        self.config = config
        self.verbose = verbose

        # Initialize components
        self.data_manager = CrossSecMomDataManager(
            data_dir=str(config.data.data_dir)
        )

        self.feature_engineer = CrossSecMomFeatureEngineer(
            asset_types=config.asset_types.__dict__,
            lookbacks_short=config.features.lookbacks['short'],
            lookbacks_long=config.features.lookbacks['long'],
            corr_window=config.features.corr_window,
            clip_std_multiple=config.features.clip_std_multiple
        )

        self.allocator = KofNAllocator(
            base_k=config.portfolio.base_k,
            alpha_min=config.portfolio.alpha_min,
            single_etf_max=config.portfolio.limits['single_etf_max'],
            equity_max=config.portfolio.limits['equity_max'],
            high_yield_max=config.portfolio.limits['high_yield_max'],
            real_assets_max=config.portfolio.limits['real_assets_max'],
            no_trade_band=config.portfolio.no_trade_band,
            asset_types=config.asset_types.__dict__
        )

        self.risk_manager = RiskOverrideManager(
            crash_config=config.risk_overrides.crash_regime,
            meltup_config=config.risk_overrides.meltup_regime
        )

        # Storage
        self.prices = None
        self.returns = None
        self.macro_data = None
        self.labels = None
        self.features = None

    def load_data(self):
        """Load all data (ETF prices + macro)."""
        print("\n" + "=" * 70)
        print("LOADING DATA")
        print("=" * 70)

        # Load ETF prices
        self.prices, self.returns = self.data_manager.load_or_download_etf_prices(
            tickers=self.config.data.universe,
            start_date=self.config.data.start_date,
            end_date=self.config.data.end_date
        )

        # Load macro data
        self.macro_data = self.data_manager.load_or_download_macro_data(
            macro_tickers=self.config.data.macro_tickers,
            start_date=self.config.data.start_date,
            end_date=self.config.data.end_date
        )

        print("=" * 70 + "\n")

    def compute_labels_and_features(self):
        """Compute labels and features for entire dataset."""
        print("\n" + "=" * 70)
        print("COMPUTING LABELS AND FEATURES")
        print("=" * 70)

        # Compute labels
        self.labels = compute_labels(
            prices=self.prices,
            forecast_horizon=self.config.labels.forecast_horizon,
            execution_lag=self.config.labels.execution_lag
        )

        # Compute features
        self.features = self.feature_engineer.compute_features(
            prices=self.prices,
            returns=self.returns,
            macro_data=self.macro_data
        )

        print("=" * 70 + "\n")

    def generate_windows(self) -> list:
        """Generate walk-forward windows."""
        trading_days_per_year = 252
        train_days = self.config.walk_forward.train_years * trading_days_per_year
        test_days = self.config.walk_forward.test_years * trading_days_per_year
        slide_days = self.config.walk_forward.slide_years * trading_days_per_year

        # Get available dates from features (aligned with labels)
        available_dates = self.features.index.get_level_values('date').unique().sort_values()

        windows = []
        window_id = 0

        # Start from first valid training window
        start_idx = train_days

        while start_idx + test_days <= len(available_dates):
            train_start_idx = start_idx - train_days
            train_end_idx = start_idx - 1
            test_start_idx = start_idx
            test_end_idx = start_idx + test_days - 1

            if test_end_idx >= len(available_dates):
                test_end_idx = len(available_dates) - 1

            window = WalkForwardWindow(
                train_start=available_dates[train_start_idx],
                train_end=available_dates[train_end_idx],
                test_start=available_dates[test_start_idx],
                test_end=available_dates[test_end_idx],
                window_id=window_id
            )

            windows.append(window)
            window_id += 1

            # Slide forward
            start_idx += slide_days

        return windows

    def run(self) -> Dict:
        """
        Run walk-forward backtest.

        Returns:
            Dict with results
        """
        # Load data
        self.load_data()

        # Compute labels and features
        self.compute_labels_and_features()

        # Generate windows
        windows = self.generate_windows()

        print("\n" + "=" * 70)
        print(f"WALK-FORWARD BACKTEST - {len(windows)} WINDOWS")
        print("=" * 70)

        # Storage for results
        all_test_returns = []
        all_test_weights = []
        window_results = []

        for window in windows:
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"Window {window.window_id + 1}/{len(windows)}")
                print(f"  Train: {window.train_start.date()} to {window.train_end.date()}")
                print(f"  Test:  {window.test_start.date()} to {window.test_end.date()}")
                print(f"{'='*70}")

            try:
                window_result = self._run_window(window)
                window_results.append(window_result)

                # Collect returns and weights
                all_test_returns.append(window_result['test_returns'])
                all_test_weights.append(window_result['test_weights'])

            except Exception as e:
                print(f"  [ERROR] Window {window.window_id} failed: {e}")
                import traceback
                traceback.print_exc()

        # Concatenate all test periods
        if all_test_returns:
            oos_returns = pd.concat(all_test_returns)
            oos_weights = pd.concat(all_test_weights)
        else:
            oos_returns = pd.Series(dtype=float)
            oos_weights = pd.DataFrame()

        print("\n" + "=" * 70)
        print("BACKTEST COMPLETE")
        print(f"  Total OOS periods: {len(oos_returns)}")
        if len(oos_returns) > 0:
            print(f"  Date range: {oos_returns.index[0].date()} to {oos_returns.index[-1].date()}")
        print("=" * 70 + "\n")

        return {
            'oos_returns': oos_returns,
            'oos_weights': oos_weights,
            'window_results': window_results,
            'prices': self.prices,
            'returns': self.returns
        }

    def _run_window(self, window: WalkForwardWindow) -> Dict:
        """Run single walk-forward window."""
        # Extract training data
        train_dates_mask = (
            (self.features.index.get_level_values('date') >= window.train_start) &
            (self.features.index.get_level_values('date') <= window.train_end)
        )
        train_features = self.features[train_dates_mask]

        train_labels_mask = (
            (self.labels.index >= window.train_start) &
            (self.labels.index <= window.train_end)
        )
        train_labels = self.labels[train_labels_mask]

        # Convert labels to long format
        train_labels_long = train_labels.stack()
        train_labels_long.index.names = ['date', 'etf']

        # Fit scaler
        print("  Fitting scaler...")
        scaler = FeatureScaler()
        train_features_scaled = scaler.fit_transform(train_features)

        # Fit model
        print("  Fitting model...")
        model = ElasticNetPredictor(
            l1_ratio_grid=self.config.model.hyperparam_grid['l1_ratio'],
            alpha_grid=self.config.model.hyperparam_grid['alpha'],
            cv_splits=self.config.model.cv['n_splits'],
            max_iter=self.config.model.max_iter,
            tol=self.config.model.tol,
            random_state=self.config.model.random_state
        )

        model.fit(train_features_scaled, train_labels_long)

        # Extract test data
        test_dates_mask = (
            (self.features.index.get_level_values('date') >= window.test_start) &
            (self.features.index.get_level_values('date') <= window.test_end)
        )
        test_features = self.features[test_dates_mask]
        test_features_scaled = scaler.transform(test_features)

        # Get test dates
        test_dates = test_features.index.get_level_values('date').unique().sort_values()

        # Reset allocator for new window
        self.allocator.reset()

        # Run daily predictions and portfolio construction
        print(f"  Running {len(test_dates)} test days...")
        test_returns_list = []
        test_weights_list = []

        for date in test_dates:
            # Get features for this date
            date_features = test_features_scaled.xs(date, level='date')

            # Get macro features (same across all ETFs)
            macro_features = date_features.iloc[0][[
                'vix_level', 'vix_z_1y', 'yc_slope', 'short_rate', 'credit_proxy_20',
                'crash_flag', 'meltup_flag', 'high_vol', 'low_vol'
            ]]

            # Predict alphas
            pred_alphas_long = model.predict(date_features)
            pred_alphas = pred_alphas_long  # Already has (date, etf) index

            # Apply risk overrides
            pred_alphas_adj, k_eff, caps_override = self.risk_manager.apply_overrides(
                predicted_alphas=pred_alphas,
                features=macro_features,
                base_k=self.config.portfolio.base_k
            )

            # Construct portfolio
            target_weights = self.allocator.allocate(
                predicted_alphas=pred_alphas_adj,
                k_effective=k_eff,
                caps_override=caps_override
            )

            # Store weights
            test_weights_list.append(target_weights.to_frame(date).T)

            # Calculate next-day return (execution lag already in labels)
            # We use the return from date to date+1
            next_date_idx = self.returns.index.get_loc(date) + 1
            if next_date_idx < len(self.returns):
                next_date = self.returns.index[next_date_idx]
                asset_returns = self.returns.loc[next_date]

                # Portfolio return
                port_return = (target_weights * asset_returns).sum()
                test_returns_list.append(pd.Series(port_return, index=[next_date]))

        # Concatenate test results
        test_returns = pd.concat(test_returns_list) if test_returns_list else pd.Series(dtype=float)
        test_weights = pd.concat(test_weights_list) if test_weights_list else pd.DataFrame()

        return {
            'window_id': window.window_id,
            'train_start': window.train_start,
            'train_end': window.train_end,
            'test_start': window.test_start,
            'test_end': window.test_end,
            'test_returns': test_returns,
            'test_weights': test_weights,
            'model': model,
            'scaler': scaler
        }
