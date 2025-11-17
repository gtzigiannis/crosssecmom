"""
Transaction cost handling for cross-sectional momentum strategy.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


def calculate_turnover(
    current_weights: pd.Series,
    target_weights: pd.Series,
    returns: Optional[pd.Series] = None
) -> float:
    """
    Calculate portfolio turnover.

    Args:
        current_weights: Current position weights
        target_weights: Target position weights
        returns: Optional returns to adjust for drift

    Returns:
        Turnover as fraction of portfolio traded
    """
    # Align indices
    all_etfs = current_weights.index.union(target_weights.index)
    current = current_weights.reindex(all_etfs, fill_value=0.0)
    target = target_weights.reindex(all_etfs, fill_value=0.0)

    if returns is not None:
        # Adjust current weights for drift from returns
        returns_aligned = returns.reindex(all_etfs, fill_value=0.0)
        drift = current * returns_aligned
        current = current + drift

        # Renormalize
        total = current.sum()
        if total > 0:
            current = current / total

    # Turnover = sum of absolute weight changes
    turnover = (target - current).abs().sum()

    return turnover


def apply_transaction_costs(
    portfolio_returns: pd.Series,
    weights_history: pd.DataFrame,
    returns_history: pd.DataFrame,
    cost_bps: float = 3.0
) -> pd.Series:
    """
    Apply transaction costs to strategy returns.

    Args:
        portfolio_returns: Gross portfolio returns Series
        weights_history: DataFrame of target weights (date x ETF)
        returns_history: DataFrame of asset returns (date x ETF)
        cost_bps: Transaction cost in basis points per side

    Returns:
        Net returns after transaction costs
    """
    cost_rate = cost_bps / 10000.0  # Convert bps to decimal

    # Calculate daily turnover
    daily_costs = []

    prev_weights = pd.Series(0.0, index=weights_history.columns)

    for date in weights_history.index:
        target_weights = weights_history.loc[date]

        if date in returns_history.index:
            asset_returns = returns_history.loc[date]
        else:
            asset_returns = None

        # Calculate turnover
        turnover = calculate_turnover(prev_weights, target_weights, asset_returns)

        # Cost = turnover * cost_rate
        cost = turnover * cost_rate
        daily_costs.append(cost)

        # Update previous weights
        prev_weights = target_weights

    # Convert to Series
    costs_series = pd.Series(daily_costs, index=weights_history.index)

    # Subtract costs from returns
    net_returns = portfolio_returns - costs_series

    return net_returns


def calculate_trading_metrics(
    weights_history: pd.DataFrame,
    returns_history: pd.DataFrame
) -> Dict[str, float]:
    """
    Calculate trading metrics.

    Args:
        weights_history: DataFrame of weights (date x ETF)
        returns_history: DataFrame of returns (date x ETF)

    Returns:
        Dict of metrics
    """
    turnovers = []
    prev_weights = pd.Series(0.0, index=weights_history.columns)

    for date in weights_history.index:
        target_weights = weights_history.loc[date]

        if date in returns_history.index:
            asset_returns = returns_history.loc[date]
        else:
            asset_returns = None

        turnover = calculate_turnover(prev_weights, target_weights, asset_returns)
        turnovers.append(turnover)

        prev_weights = target_weights

    avg_turnover = np.mean(turnovers)
    avg_n_positions = (weights_history > 0).sum(axis=1).mean()
    avg_invested = weights_history.sum(axis=1).mean()

    return {
        'avg_daily_turnover': avg_turnover,
        'avg_n_positions': avg_n_positions,
        'avg_invested_pct': avg_invested
    }
