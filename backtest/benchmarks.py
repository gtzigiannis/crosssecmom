"""
Benchmark strategies for comparison.

Implements:
1. Equal-weight all ETFs (monthly rebalanced)
2. Simple cross-sectional momentum (60-day, no ML)
"""

import numpy as np
import pandas as pd
from typing import Tuple


def equal_weight_benchmark(
    returns: pd.DataFrame,
    rebalance_freq: str = 'ME'  # Month End
) -> pd.Series:
    """
    Equal-weight benchmark with periodic rebalancing.

    Args:
        returns: Returns DataFrame (date x ETF)
        rebalance_freq: Rebalancing frequency ('ME' = monthly)

    Returns:
        Benchmark returns Series
    """
    print("[Benchmark] Computing equal-weight benchmark...")

    n_assets = len(returns.columns)
    ew_weight = 1.0 / n_assets

    # Create rebalancing schedule
    rebal_dates = returns.resample(rebalance_freq).last().index

    # Initialize weights
    weights = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)

    # Set weights at rebalancing dates
    for date in rebal_dates:
        if date in weights.index:
            weights.loc[date] = ew_weight

    # Forward fill weights
    weights = weights.replace(0, np.nan).ffill().fillna(ew_weight)

    # Calculate returns
    bench_returns = (weights * returns).sum(axis=1)

    print(f"  EW Benchmark: {len(bench_returns)} days")

    return bench_returns


def simple_momentum_benchmark(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    lookback: int = 60,
    top_k: int = 6,
    rebalance_freq: str = 'ME'
) -> pd.Series:
    """
    Simple cross-sectional momentum benchmark.

    Strategy:
    - Rank ETFs by cumulative return over lookback period
    - Select top K
    - Equal-weight among selected
    - Rebalance monthly

    Args:
        prices: Prices DataFrame (date x ETF)
        returns: Returns DataFrame (date x ETF)
        lookback: Lookback period in days
        top_k: Number of top ETFs to hold
        rebalance_freq: Rebalancing frequency

    Returns:
        Benchmark returns Series
    """
    print(f"[Benchmark] Computing simple momentum ({lookback}d, top {top_k})...")

    # Calculate rolling returns
    rolling_returns = np.log(prices / prices.shift(lookback))

    # Create rebalancing schedule
    rebal_dates = returns.resample(rebalance_freq).last().index

    # Initialize weights
    weights = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)

    # Set weights at rebalancing dates
    for date in rebal_dates:
        if date not in rolling_returns.index:
            continue

        # Rank by momentum
        mom = rolling_returns.loc[date].dropna()

        if len(mom) < top_k:
            continue

        top_etfs = mom.nlargest(top_k).index

        # Equal weight
        weight = 1.0 / top_k
        weights.loc[date, top_etfs] = weight

    # Forward fill weights
    for col in weights.columns:
        weights[col] = weights[col].replace(0, np.nan).ffill().fillna(0)

    # Calculate returns
    bench_returns = (weights * returns).sum(axis=1)

    print(f"  Simple Momentum: {len(bench_returns)} days")

    return bench_returns


def compute_all_benchmarks(
    prices: pd.DataFrame,
    returns: pd.DataFrame
) -> dict:
    """
    Compute all benchmarks.

    Args:
        prices: Prices DataFrame
        returns: Returns DataFrame

    Returns:
        Dict of {name: returns_series}
    """
    benchmarks = {}

    # Equal weight
    benchmarks['Equal Weight'] = equal_weight_benchmark(returns, rebalance_freq='ME')

    # Simple momentum
    benchmarks['Simple Momentum (60d)'] = simple_momentum_benchmark(
        prices, returns, lookback=60, top_k=6, rebalance_freq='ME'
    )

    return benchmarks
