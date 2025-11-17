"""
K-of-N Portfolio Allocator for Cross-Sectional Momentum Strategy.

Implements:
- Long-only, K-of-N selection based on predicted alphas
- Position caps (single ETF, asset class)
- No-trade bands
- Cash allocation for excess capital
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import warnings


class KofNAllocator:
    """K-of-N long-only portfolio allocator with caps and constraints."""

    def __init__(
        self,
        base_k: int = 6,
        alpha_min: float = 0.0,
        single_etf_max: float = 0.25,
        equity_max: float = 0.70,
        high_yield_max: float = 0.20,
        real_assets_max: float = 0.40,
        no_trade_band: float = 0.02,
        asset_types: Optional[Dict[str, List[str]]] = None
    ):
        """
        Initialize K-of-N allocator.

        Args:
            base_k: Target number of long positions
            alpha_min: Minimum alpha threshold
            single_etf_max: Maximum weight per ETF
            equity_max: Maximum equity exposure
            high_yield_max: Maximum HYG exposure
            real_assets_max: Maximum real assets (GLD + DBC) exposure
            no_trade_band: No-trade band (abs weight change threshold)
            asset_types: Dict of asset type classifications
        """
        self.base_k = base_k
        self.alpha_min = alpha_min
        self.single_etf_max = single_etf_max
        self.equity_max = equity_max
        self.high_yield_max = high_yield_max
        self.real_assets_max = real_assets_max
        self.no_trade_band = no_trade_band
        self.asset_types = asset_types or {}

        # Track previous weights for no-trade band
        self.prev_target_weights = {}

    def allocate(
        self,
        predicted_alphas: pd.Series,
        k_effective: Optional[int] = None,
        caps_override: Optional[Dict[str, float]] = None
    ) -> pd.Series:
        """
        Compute target portfolio weights.

        Args:
            predicted_alphas: Series of predicted alphas (ETF -> alpha)
            k_effective: Override for K (e.g., from risk module)
            caps_override: Override for position caps

        Returns:
            Series of target weights (ETF -> weight), sums to <= 1.0
        """
        k = k_effective if k_effective is not None else self.base_k

        # Apply caps
        caps = {
            'single_etf_max': self.single_etf_max,
            'equity_max': self.equity_max,
            'high_yield_max': self.high_yield_max,
            'real_assets_max': self.real_assets_max
        }

        if caps_override:
            caps.update(caps_override)

        # Step 1: Select top K ETFs above alpha_min
        filtered_alphas = predicted_alphas[predicted_alphas > self.alpha_min]

        if len(filtered_alphas) == 0:
            # All cash
            return pd.Series(0.0, index=predicted_alphas.index)

        # Sort by alpha descending and take top K
        sorted_alphas = filtered_alphas.sort_values(ascending=False)
        selected_etfs = sorted_alphas.head(k).index.tolist()

        if len(selected_etfs) == 0:
            return pd.Series(0.0, index=predicted_alphas.index)

        # Step 2: Initial equal weights
        M = len(selected_etfs)
        raw_weights = pd.Series(1.0 / M, index=selected_etfs)

        # Step 3: Apply caps and constraints
        final_weights = self._apply_caps(raw_weights, caps)

        # Step 4: Expand to full universe (add zeros for non-selected)
        all_weights = pd.Series(0.0, index=predicted_alphas.index)
        all_weights.loc[final_weights.index] = final_weights

        # Step 5: Apply no-trade band
        if len(self.prev_target_weights) > 0:
            all_weights = self._apply_no_trade_band(all_weights)

        # Update previous weights
        self.prev_target_weights = all_weights.to_dict()

        return all_weights

    def _apply_caps(
        self,
        weights: pd.Series,
        caps: Dict[str, float]
    ) -> pd.Series:
        """Apply position and asset class caps."""
        final_weights = weights.copy()

        # Step 1: Apply single ETF cap
        capped = final_weights.clip(upper=caps['single_etf_max'])

        if (capped < final_weights).any():
            # Rescale remaining
            excess = (final_weights - capped).sum()
            uncapped_mask = capped < caps['single_etf_max']

            if uncapped_mask.sum() > 0:
                # Distribute excess proportionally to uncapped
                scale_factor = 1 + excess / capped[uncapped_mask].sum()
                capped[uncapped_mask] = (capped[uncapped_mask] * scale_factor).clip(upper=caps['single_etf_max'])

        final_weights = capped

        # Step 2: Apply asset class caps
        # Equity cap
        equity_etfs = [etf for etf in final_weights.index if etf in self.asset_types.get('equity', [])]
        if equity_etfs:
            equity_weight = final_weights[equity_etfs].sum()
            if equity_weight > caps['equity_max']:
                scale = caps['equity_max'] / equity_weight
                final_weights[equity_etfs] *= scale

        # HYG cap
        if 'HYG' in final_weights.index:
            if final_weights['HYG'] > caps['high_yield_max']:
                final_weights['HYG'] = caps['high_yield_max']

        # Real assets cap (GLD + DBC)
        real_asset_etfs = [etf for etf in final_weights.index if etf in ['GLD', 'DBC']]
        if real_asset_etfs:
            real_assets_weight = final_weights[real_asset_etfs].sum()
            if real_assets_weight > caps['real_assets_max']:
                scale = caps['real_assets_max'] / real_assets_weight
                final_weights[real_asset_etfs] *= scale

        # Ensure weights sum to <= 1.0 (rest is cash)
        total_weight = final_weights.sum()
        if total_weight > 1.0:
            final_weights = final_weights / total_weight

        return final_weights

    def _apply_no_trade_band(self, new_weights: pd.Series) -> pd.Series:
        """Apply no-trade band to avoid excessive turnover."""
        adjusted_weights = new_weights.copy()

        for etf in new_weights.index:
            prev_weight = self.prev_target_weights.get(etf, 0.0)
            new_weight = new_weights[etf]

            weight_change = abs(new_weight - prev_weight)

            if weight_change < self.no_trade_band:
                # Keep previous weight
                adjusted_weights[etf] = prev_weight

        return adjusted_weights

    def check_diversification(self, weights: pd.Series) -> Dict[str, any]:
        """
        Check diversification of portfolio.

        Returns:
            Dict with diversification metrics and warnings
        """
        result = {
            'n_positions': (weights > 0).sum(),
            'total_invested': weights.sum(),
            'cash_allocation': 1.0 - weights.sum(),
            'warnings': []
        }

        # Check asset type diversity
        asset_type_exposure = {}

        for asset_type, etf_list in self.asset_types.items():
            exposure = weights[[etf for etf in etf_list if etf in weights.index]].sum()
            asset_type_exposure[asset_type] = exposure

        result['asset_type_exposure'] = asset_type_exposure

        # Warn if all exposure in one type
        non_zero_types = sum(1 for exp in asset_type_exposure.values() if exp > 0.01)

        if non_zero_types == 1:
            result['warnings'].append("Portfolio concentrated in single asset type")

        # Warn if very high cash
        if result['cash_allocation'] > 0.5:
            result['warnings'].append(f"High cash allocation: {result['cash_allocation']:.1%}")

        return result

    def reset(self):
        """Reset previous weights (e.g., at start of new test window)."""
        self.prev_target_weights = {}
