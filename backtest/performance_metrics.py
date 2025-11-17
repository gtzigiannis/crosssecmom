"""
Performance metrics calculation for cross-sectional momentum strategy.

Reuses patterns from alpha_signals/utils/performance.py.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass, asdict


@dataclass
class PerformanceMetrics:
    """Container for strategy performance metrics."""
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    cagr: float
    volatility: float
    max_drawdown: float
    avg_drawdown: float
    win_rate: float
    profit_factor: float
    total_return: float
    skewness: float
    kurtosis: float

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return asdict(self)

    def to_series(self) -> pd.Series:
        """Convert to Series."""
        return pd.Series(asdict(self))


class PerformanceCalculator:
    """Unified performance metrics calculator."""

    def __init__(
        self,
        risk_free_rate: float = 0.02,
        trading_days_per_year: int = 252
    ):
        """
        Initialize calculator.

        Args:
            risk_free_rate: Annual risk-free rate (default 2%)
            trading_days_per_year: Trading days per year (default 252)
        """
        self.rf_rate = risk_free_rate
        self.trading_days = trading_days_per_year
        self.rf_daily = risk_free_rate / trading_days_per_year

    def calculate_sharpe(self, returns: pd.Series) -> float:
        """Calculate Sharpe ratio."""
        if len(returns) == 0 or returns.std() == 0:
            return 0.0

        excess_returns = returns - self.rf_daily
        sharpe = excess_returns.mean() / returns.std() * np.sqrt(self.trading_days)
        return sharpe

    def calculate_sortino(self, returns: pd.Series) -> float:
        """Calculate Sortino ratio (downside deviation)."""
        if len(returns) == 0:
            return 0.0

        excess_returns = returns - self.rf_daily
        downside_returns = returns[returns < 0]

        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return 0.0

        sortino = excess_returns.mean() / downside_returns.std() * np.sqrt(self.trading_days)
        return sortino

    def calculate_cagr(self, returns: pd.Series) -> float:
        """Calculate compound annual growth rate."""
        if len(returns) == 0:
            return 0.0

        total_return = (1 + returns).prod() - 1
        years = len(returns) / self.trading_days

        if years == 0:
            return 0.0

        cagr = (1 + total_return) ** (1 / years) - 1
        return cagr

    def calculate_volatility(self, returns: pd.Series) -> float:
        """Calculate annualized volatility."""
        if len(returns) == 0:
            return 0.0

        vol = returns.std() * np.sqrt(self.trading_days)
        return vol

    def calculate_max_drawdown(self, returns: pd.Series) -> float:
        """Calculate maximum drawdown."""
        if len(returns) == 0:
            return 0.0

        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.expanding().max()
        drawdown = (cum_returns - running_max) / running_max
        max_dd = drawdown.min()

        return max_dd

    def calculate_avg_drawdown(self, returns: pd.Series) -> float:
        """Calculate average drawdown."""
        if len(returns) == 0:
            return 0.0

        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.expanding().max()
        drawdown = (cum_returns - running_max) / running_max

        # Only consider periods in drawdown
        drawdowns = drawdown[drawdown < 0]

        if len(drawdowns) == 0:
            return 0.0

        return drawdowns.mean()

    def calculate_calmar(self, returns: pd.Series) -> float:
        """Calculate Calmar ratio (CAGR / Max Drawdown)."""
        cagr = self.calculate_cagr(returns)
        max_dd = abs(self.calculate_max_drawdown(returns))

        if max_dd == 0:
            return 0.0

        calmar = cagr / max_dd
        return calmar

    def calculate_win_rate(self, returns: pd.Series) -> float:
        """Calculate win rate (% of positive return days)."""
        if len(returns) == 0:
            return 0.0

        win_rate = (returns > 0).sum() / len(returns)
        return win_rate

    def calculate_profit_factor(self, returns: pd.Series) -> float:
        """Calculate profit factor (gross profit / gross loss)."""
        if len(returns) == 0:
            return 0.0

        profits = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())

        if losses == 0:
            return np.inf if profits > 0 else 0.0

        profit_factor = profits / losses
        return profit_factor

    def calculate_all_metrics(self, returns: pd.Series) -> PerformanceMetrics:
        """
        Calculate all performance metrics.

        Args:
            returns: Series of strategy returns

        Returns:
            PerformanceMetrics object
        """
        if len(returns) == 0:
            return PerformanceMetrics(
                sharpe_ratio=0.0,
                sortino_ratio=0.0,
                calmar_ratio=0.0,
                cagr=0.0,
                volatility=0.0,
                max_drawdown=0.0,
                avg_drawdown=0.0,
                win_rate=0.0,
                profit_factor=0.0,
                total_return=0.0,
                skewness=0.0,
                kurtosis=0.0
            )

        return PerformanceMetrics(
            sharpe_ratio=self.calculate_sharpe(returns),
            sortino_ratio=self.calculate_sortino(returns),
            calmar_ratio=self.calculate_calmar(returns),
            cagr=self.calculate_cagr(returns),
            volatility=self.calculate_volatility(returns),
            max_drawdown=self.calculate_max_drawdown(returns),
            avg_drawdown=self.calculate_avg_drawdown(returns),
            win_rate=self.calculate_win_rate(returns),
            profit_factor=self.calculate_profit_factor(returns),
            total_return=(1 + returns).prod() - 1,
            skewness=returns.skew(),
            kurtosis=returns.kurtosis()
        )

    def compare_strategies(
        self,
        strategies: Dict[str, pd.Series],
        benchmark: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Compare multiple strategies and optionally a benchmark.

        Args:
            strategies: Dict of {name: returns_series}
            benchmark: Optional benchmark returns series

        Returns:
            DataFrame with metrics for each strategy
        """
        results = {}

        for name, returns in strategies.items():
            metrics = self.calculate_all_metrics(returns)
            results[name] = metrics.to_dict()

        if benchmark is not None:
            metrics = self.calculate_all_metrics(benchmark)
            results['Benchmark'] = metrics.to_dict()

        df = pd.DataFrame(results).T

        # Sort by Sharpe ratio
        df = df.sort_values('sharpe_ratio', ascending=False)

        return df

    def print_comparison(
        self,
        strategies: Dict[str, pd.Series],
        benchmark: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Print formatted comparison table.

        Args:
            strategies: Dict of {name: returns_series}
            benchmark: Optional benchmark returns series

        Returns:
            DataFrame with metrics
        """
        df = self.compare_strategies(strategies, benchmark)

        # Format for display
        display_cols = [
            'sharpe_ratio', 'cagr', 'volatility',
            'max_drawdown', 'calmar_ratio', 'win_rate'
        ]

        df_display = df[display_cols].copy()

        # Format percentages
        df_display['cagr'] = df_display['cagr'].apply(lambda x: f"{x*100:.1f}%")
        df_display['volatility'] = df_display['volatility'].apply(lambda x: f"{x*100:.1f}%")
        df_display['max_drawdown'] = df_display['max_drawdown'].apply(lambda x: f"{x*100:.1f}%")
        df_display['win_rate'] = df_display['win_rate'].apply(lambda x: f"{x*100:.1f}%")

        # Format ratios
        df_display['sharpe_ratio'] = df_display['sharpe_ratio'].apply(lambda x: f"{x:.2f}")
        df_display['calmar_ratio'] = df_display['calmar_ratio'].apply(lambda x: f"{x:.2f}")

        # Rename columns for display
        df_display.columns = ['Sharpe', 'CAGR', 'Volatility', 'Max DD', 'Calmar', 'Win Rate']

        print("\n" + "="*80)
        print("PERFORMANCE COMPARISON")
        print("="*80)
        print(df_display.to_string())
        print("="*80)

        return df
