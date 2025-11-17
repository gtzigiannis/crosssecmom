"""
Risk overrides for crash and melt-up regimes.

Implements regime-dependent adjustments to portfolio construction:
- Crash regime: Reduce K, tighten caps, boost defensives
- Melt-up regime: Allow slightly higher K
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


class RiskOverrideManager:
    """Manages risk overrides based on market regime."""

    def __init__(
        self,
        crash_config: Dict,
        meltup_config: Dict,
        defensive_etfs: List[str] = None
    ):
        """
        Initialize risk override manager.

        Args:
            crash_config: Crash regime configuration
            meltup_config: Melt-up regime configuration
            defensive_etfs: List of defensive ETFs (BNDW, IEF, SHY, LQD, GLD)
        """
        self.crash_config = crash_config
        self.meltup_config = meltup_config
        self.defensive_etfs = defensive_etfs or ['BNDW', 'IEF', 'SHY', 'LQD', 'GLD']

    def detect_regime(
        self,
        features: pd.Series
    ) -> str:
        """
        Detect current market regime.

        Args:
            features: Series of macro features for current date

        Returns:
            'crash', 'meltup', or 'normal'
        """
        crash_flag = features.get('crash_flag', 0)
        meltup_flag = features.get('meltup_flag', 0)
        vix_z = features.get('vix_z_1y', 0)

        # Crash regime: Market in distress (VIX high)
        if crash_flag == 1 or vix_z > self.crash_config['trigger_vix_z']:
            return 'crash'

        # Melt-up regime: Low volatility, bullish environment (VIX low/collapsed)
        # Trigger when meltup_flag is set AND VIX z-score is sufficiently LOW (depressed)
        if meltup_flag == 1 and vix_z < self.meltup_config.get('trigger_vix_z_max', 0.5):
            return 'meltup'

        return 'normal'

    def apply_overrides(
        self,
        predicted_alphas: pd.Series,
        features: pd.Series,
        base_k: int
    ) -> Tuple[pd.Series, int, Dict[str, float]]:
        """
        Apply risk overrides based on regime.

        Args:
            predicted_alphas: Series of predicted alphas
            features: Series of macro features for current date
            base_k: Base K parameter

        Returns:
            Tuple of (adjusted_alphas, effective_k, caps_override)
        """
        regime = self.detect_regime(features)

        if regime == 'crash':
            return self._apply_crash_overrides(predicted_alphas, features, base_k)
        elif regime == 'meltup':
            return self._apply_meltup_overrides(predicted_alphas, features, base_k)
        else:
            # Normal regime - no overrides
            return predicted_alphas, base_k, {}

    def _apply_crash_overrides(
        self,
        predicted_alphas: pd.Series,
        features: pd.Series,
        base_k: int
    ) -> Tuple[pd.Series, int, Dict[str, float]]:
        """Apply crash regime overrides."""
        # Reduce effective K
        k_eff = min(base_k, self.crash_config['k_min'])

        # Boost defensive ETFs
        adjusted_alphas = predicted_alphas.copy()

        if self.crash_config.get('defensive_boost', False):
            for etf in self.defensive_etfs:
                if etf in adjusted_alphas.index:
                    # Boost defensive ETF alphas
                    adjusted_alphas[etf] = adjusted_alphas[etf] + 0.01  # Small boost

        # Tighten caps
        caps_override = {
            'equity_max': self.crash_config['equity_max'],
            'max_invested': self.crash_config['max_invested']
        }

        return adjusted_alphas, k_eff, caps_override

    def _apply_meltup_overrides(
        self,
        predicted_alphas: pd.Series,
        features: pd.Series,
        base_k: int
    ) -> Tuple[pd.Series, int, Dict[str, float]]:
        """Apply melt-up regime overrides."""
        # Increase effective K
        k_bonus = self.meltup_config.get('k_bonus', 1)
        k_eff = base_k + k_bonus

        # Maintain caps (no special adjustments)
        caps_override = {}

        return predicted_alphas, k_eff, caps_override

    def get_regime_info(self, features: pd.Series) -> Dict[str, any]:
        """
        Get information about current regime.

        Args:
            features: Series of macro features

        Returns:
            Dict with regime information
        """
        regime = self.detect_regime(features)

        info = {
            'regime': regime,
            'crash_flag': features.get('crash_flag', 0),
            'meltup_flag': features.get('meltup_flag', 0),
            'vix_z_1y': features.get('vix_z_1y', 0),
            'vix_level': features.get('vix_level', 0)
        }

        return info
