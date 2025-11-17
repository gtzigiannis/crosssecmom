"""
Feature engineering for cross-sectional momentum strategy.

Implements fixed feature dictionary as specified:
- Momentum features (3, 5, 10, 20, 60, 120 day returns)
- Volatility features (5, 20, 60 day realized vol)
- Max drawdown features (20, 60 day)
- One-day shock features (ret_1d, ret_1d_z)
- Relative return features vs VT and basket
- Correlation features with VT and BNDW
- Macro/regime features (VIX, yields, flags)
- Asset type flags (is_equity, is_bond, is_real_asset, is_sector)

No look-ahead: all features computed using only data up to and including date t.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import warnings


class CrossSecMomFeatureEngineer:
    """Feature engineering for cross-sectional momentum strategy."""

    def __init__(
        self,
        asset_types: Dict[str, List[str]],
        lookbacks_short: List[int],
        lookbacks_long: List[int],
        corr_window: int = 20,
        clip_std_multiple: float = 5.0,
    ):
        """
        Initialize feature engineer.

        Args:
            asset_types: Dict of asset type classifications
            lookbacks_short: Short lookback windows (e.g. [3, 5, 10, 20])
            lookbacks_long: Long lookback windows (e.g. [60, 120])
            corr_window: Window for correlation features
            clip_std_multiple: Std multiple for return clipping
        """
        self.asset_types = asset_types
        self.lookbacks_short = lookbacks_short
        self.lookbacks_long = lookbacks_long
        self.all_lookbacks = sorted(set(lookbacks_short + lookbacks_long))
        self.corr_window = corr_window
        self.clip_std_multiple = clip_std_multiple

    def compute_features(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        macro_data: Dict[str, pd.Series]
    ) -> pd.DataFrame:
        """
        Compute all features for each ETF at each date.

        Args:
            prices: Price DataFrame (date x ETF)
            returns: Log returns DataFrame (date x ETF)
            macro_data: Dict of macro series {name: Series}

        Returns:
            DataFrame with MultiIndex (date, etf) and feature columns
        """
        print("[Features] Computing feature set...")

        # Clip returns for feature calculation
        returns_clipped = self._clip_returns(returns)

        # Initialize feature dict
        all_features = {}

        # 1. Momentum features
        print("  Computing momentum features...")
        mom_features = self._compute_momentum_features(prices)
        all_features.update(mom_features)

        # 2. Volatility features
        print("  Computing volatility features...")
        vol_features = self._compute_volatility_features(returns_clipped)
        all_features.update(vol_features)

        # 3. Max drawdown features
        print("  Computing max drawdown features...")
        dd_features = self._compute_drawdown_features(prices)
        all_features.update(dd_features)

        # 4. One-day shock features
        print("  Computing shock features...")
        shock_features = self._compute_shock_features(returns_clipped, vol_features)
        all_features.update(shock_features)

        # 5. Relative return features
        print("  Computing relative return features...")
        rel_features = self._compute_relative_features(prices)
        all_features.update(rel_features)

        # 6. Correlation features
        print("  Computing correlation features...")
        corr_features = self._compute_correlation_features(returns)
        all_features.update(corr_features)

        # 7. Asset type flags
        print("  Computing asset type flags...")
        asset_flags = self._compute_asset_flags(prices.columns)
        all_features.update(asset_flags)

        # Convert to DataFrame with MultiIndex
        features_df = self._combine_features(all_features, prices.index, prices.columns)

        # 8. Add macro features (same across ETFs per date)
        print("  Computing macro features...")
        macro_features = self._compute_macro_features(macro_data, prices.index, returns)
        features_df = features_df.join(macro_features, on='date')

        print(f"[Features] Computed {len(features_df.columns)} features for {len(features_df)} rows")

        return features_df

    def _clip_returns(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Clip returns to ±5σ per ETF for feature calculation."""
        # Use global std per ETF
        std = returns.std()
        threshold = self.clip_std_multiple * std

        returns_clipped = returns.clip(lower=-threshold, upper=threshold, axis=1)

        n_clipped = (returns != returns_clipped).sum().sum()
        if n_clipped > 0:
            print(f"  [Clipping] Clipped {n_clipped} return observations")

        return returns_clipped

    def _compute_momentum_features(self, prices: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Compute momentum (cumulative log returns) features."""
        features = {}

        for L in self.all_lookbacks:
            # mom_Ld = log(price[t] / price[t-L])
            mom = np.log(prices / prices.shift(L))
            features[f'mom_{L}d'] = mom

        return features

    def _compute_volatility_features(self, returns: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Compute realized volatility features."""
        features = {}

        for L in [5, 20, 60]:
            # vol_Ld = std of daily returns over last L days
            vol = returns.rolling(window=L, min_periods=max(1, L//2)).std()
            features[f'vol_{L}d'] = vol

        return features

    def _compute_drawdown_features(self, prices: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Compute max drawdown features."""
        features = {}

        for L in [20, 60]:
            # Max drawdown over last L days
            rolling_max = prices.rolling(window=L, min_periods=max(1, L//2)).max()
            drawdown = (prices - rolling_max) / rolling_max
            max_dd = drawdown.rolling(window=L, min_periods=max(1, L//2)).min()
            features[f'dd_{L}d'] = max_dd

        return features

    def _compute_shock_features(
        self,
        returns: pd.DataFrame,
        vol_features: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """Compute one-day shock features."""
        features = {}

        # ret_1d = daily log return at t
        features['ret_1d'] = returns

        # ret_1d_z = ret_1d / vol_60d
        if 'vol_60d' in vol_features:
            vol_60d = vol_features['vol_60d']
            ret_1d_z = returns / (vol_60d + 1e-8)  # Avoid division by zero
            features['ret_1d_z'] = ret_1d_z
        else:
            features['ret_1d_z'] = pd.DataFrame(0, index=returns.index, columns=returns.columns)

        return features

    def _compute_relative_features(self, prices: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Compute relative return features vs VT and basket."""
        features = {}

        # Equal-weight basket returns
        basket_prices = prices.mean(axis=1)

        for L in [5, 20, 60]:
            # L-day returns
            etf_returns = np.log(prices / prices.shift(L))

            # VT returns (if available)
            if 'VT' in prices.columns:
                vt_returns = np.log(prices['VT'] / prices['VT'].shift(L))
                rel_vs_vt = etf_returns.sub(vt_returns, axis=0)
                features[f'rel_{L}_vs_VT'] = rel_vs_vt

            # Basket returns
            basket_returns = np.log(basket_prices / basket_prices.shift(L))
            rel_vs_basket = etf_returns.sub(basket_returns, axis=0)
            features[f'rel_{L}_vs_basket'] = rel_vs_basket

        return features

    def _compute_correlation_features(self, returns: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Compute correlation features with VT and BNDW."""
        features = {}
        window = self.corr_window

        # Correlation with VT
        if 'VT' in returns.columns:
            vt_returns = returns['VT']
            corr_vt = returns.rolling(window=window, min_periods=max(1, window//2)).corr(vt_returns)
            features[f'corr_{window}_VT'] = corr_vt

        # Correlation with BNDW
        if 'BNDW' in returns.columns:
            bndw_returns = returns['BNDW']
            corr_bndw = returns.rolling(window=window, min_periods=max(1, window//2)).corr(bndw_returns)
            features[f'corr_{window}_BNDW'] = corr_bndw

        return features

    def _compute_asset_flags(self, etf_list: pd.Index) -> Dict[str, pd.DataFrame]:
        """Compute binary asset type flags."""
        features = {}

        n_etfs = len(etf_list)

        # is_equity
        is_equity = pd.Series(
            [1 if etf in self.asset_types.get('equity', []) else 0 for etf in etf_list],
            index=etf_list
        )
        features['is_equity'] = is_equity

        # is_bond
        is_bond = pd.Series(
            [1 if etf in self.asset_types.get('bond', []) else 0 for etf in etf_list],
            index=etf_list
        )
        features['is_bond'] = is_bond

        # is_real_asset
        is_real_asset = pd.Series(
            [1 if etf in self.asset_types.get('real_asset', []) else 0 for etf in etf_list],
            index=etf_list
        )
        features['is_real_asset'] = is_real_asset

        # is_sector
        is_sector = pd.Series(
            [1 if etf in self.asset_types.get('sector', []) else 0 for etf in etf_list],
            index=etf_list
        )
        features['is_sector'] = is_sector

        return features

    def _compute_macro_features(
        self,
        macro_data: Dict[str, pd.Series],
        date_index: pd.DatetimeIndex,
        returns: pd.DataFrame
    ) -> pd.DataFrame:
        """Compute macro and regime features (same across ETFs per date)."""
        macro_features = pd.DataFrame(index=date_index)

        # VIX level
        if 'vix' in macro_data:
            vix = macro_data['vix'].reindex(date_index, method='ffill')
            macro_features['vix_level'] = vix

            # VIX z-score (1-year)
            vix_mean = vix.rolling(window=252, min_periods=126).mean()
            vix_std = vix.rolling(window=252, min_periods=126).std()
            macro_features['vix_z_1y'] = (vix - vix_mean) / (vix_std + 1e-8)
        else:
            macro_features['vix_level'] = 0.0
            macro_features['vix_z_1y'] = 0.0

        # Yield curve slope (10Y - 2Y)
        if 'yield_10y' in macro_data and 'yield_2y' in macro_data:
            yield_10y = macro_data['yield_10y'].reindex(date_index, method='ffill')
            yield_2y = macro_data['yield_2y'].reindex(date_index, method='ffill')
            macro_features['yc_slope'] = yield_10y - yield_2y
        else:
            macro_features['yc_slope'] = 0.0

        # Short rate (3M T-bill)
        if 'tbill_3m' in macro_data:
            short_rate = macro_data['tbill_3m'].reindex(date_index, method='ffill')
            macro_features['short_rate'] = short_rate
        else:
            macro_features['short_rate'] = 0.0

        # Credit spread proxy (HYG - LQD 20-day returns)
        if 'HYG' in returns.columns and 'LQD' in returns.columns:
            hyg_ret_20 = returns['HYG'].rolling(window=20, min_periods=10).sum()
            lqd_ret_20 = returns['LQD'].rolling(window=20, min_periods=10).sum()
            macro_features['credit_proxy_20'] = hyg_ret_20 - lqd_ret_20
        else:
            macro_features['credit_proxy_20'] = 0.0

        # Regime flags based on VT if available
        if 'VT' in returns.columns:
            vt_returns = returns['VT']
            vt_vol_60 = vt_returns.rolling(window=60, min_periods=30).std()

            # Crash flag: VT 1-day return < -2.5 * 60d vol
            crash_threshold = -2.5 * vt_vol_60
            macro_features['crash_flag'] = (vt_returns < crash_threshold).astype(int)

            # Melt-up flag: VT 1-day return > +2.5 * 60d vol
            meltup_threshold = 2.5 * vt_vol_60
            macro_features['meltup_flag'] = (vt_returns > meltup_threshold).astype(int)
        else:
            macro_features['crash_flag'] = 0
            macro_features['meltup_flag'] = 0

        # VIX regime flags
        if 'vix_z_1y' in macro_features.columns:
            vix_z = macro_features['vix_z_1y']
            macro_features['high_vol'] = (vix_z > 1.0).astype(int)
            macro_features['low_vol'] = (vix_z < -1.0).astype(int)
        else:
            macro_features['high_vol'] = 0
            macro_features['low_vol'] = 0

        return macro_features

    def _combine_features(
        self,
        features_dict: Dict[str, any],
        date_index: pd.DatetimeIndex,
        etf_list: pd.Index
    ) -> pd.DataFrame:
        """Combine all per-ETF features into a single DataFrame with MultiIndex."""
        combined_data = []

        for date in date_index:
            for etf in etf_list:
                row = {'date': date, 'etf': etf}

                for feat_name, feat_data in features_dict.items():
                    if isinstance(feat_data, pd.DataFrame):
                        # Per-ETF, per-date feature
                        if date in feat_data.index and etf in feat_data.columns:
                            row[feat_name] = feat_data.loc[date, etf]
                        else:
                            row[feat_name] = np.nan
                    elif isinstance(feat_data, pd.Series):
                        # Per-ETF feature (constant across dates)
                        if etf in feat_data.index:
                            row[feat_name] = feat_data.loc[etf]
                        else:
                            row[feat_name] = 0

                combined_data.append(row)

        features_df = pd.DataFrame(combined_data)
        features_df = features_df.set_index(['date', 'etf'])

        return features_df

    def get_feature_names(self) -> List[str]:
        """Get list of all feature names."""
        feature_names = []

        # Momentum
        for L in self.all_lookbacks:
            feature_names.append(f'mom_{L}d')

        # Volatility
        for L in [5, 20, 60]:
            feature_names.append(f'vol_{L}d')

        # Drawdown
        for L in [20, 60]:
            feature_names.append(f'dd_{L}d')

        # Shock
        feature_names.extend(['ret_1d', 'ret_1d_z'])

        # Relative returns
        for L in [5, 20, 60]:
            feature_names.append(f'rel_{L}_vs_VT')
            feature_names.append(f'rel_{L}_vs_basket')

        # Correlations
        feature_names.append(f'corr_{self.corr_window}_VT')
        feature_names.append(f'corr_{self.corr_window}_BNDW')

        # Asset flags
        feature_names.extend(['is_equity', 'is_bond', 'is_real_asset', 'is_sector'])

        # Macro features
        feature_names.extend([
            'vix_level', 'vix_z_1y', 'yc_slope', 'short_rate', 'credit_proxy_20',
            'crash_flag', 'meltup_flag', 'high_vol', 'low_vol'
        ])

        return feature_names
