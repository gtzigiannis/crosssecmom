"""
Label computation for cross-sectional momentum strategy.

Labels are defined as 10-day forward active returns:
- Forward return = log(price[t+1+H] / price[t+1]) where H=10
- Active return = forward_return - cross_sectional_mean(forward_return)

No look-ahead: uses only data available at time t for prediction.
"""

import numpy as np
import pandas as pd
from typing import Tuple


def compute_labels(
    prices: pd.DataFrame,
    forecast_horizon: int = 10,
    execution_lag: int = 1
) -> pd.DataFrame:
    """
    Compute forward active returns as labels for each ETF.

    Convention:
    - On day t, we compute features using data up to close t
    - We execute trades at close of t+execution_lag (typically t+1)
    - We measure performance from t+execution_lag to t+execution_lag+forecast_horizon

    Args:
        prices: DataFrame of prices (date x ETF)
        forecast_horizon: Forecast horizon H in trading days (default 10)
        execution_lag: Days between signal and execution (default 1)

    Returns:
        DataFrame of labels (date x ETF), aligned with feature dates
    """
    print(f"[Labels] Computing labels with H={forecast_horizon}, execution_lag={execution_lag}")

    # Calculate forward returns for each ETF
    # forward_ret[i, t] = log(price[i, t+1+H] / price[i, t+1])
    execution_prices = prices.shift(-execution_lag)
    future_prices = prices.shift(-(execution_lag + forecast_horizon))

    # Log returns
    forward_returns = np.log(future_prices / execution_prices)

    # Calculate cross-sectional mean at each date
    cs_mean = forward_returns.mean(axis=1)

    # Active returns = forward returns - cross-sectional mean
    labels = forward_returns.sub(cs_mean, axis=0)

    # Remove rows with NaN (end of series where we can't compute forward returns)
    labels = labels.dropna(how='all')

    print(f"[Labels] Computed labels for {len(labels)} dates, {len(labels.columns)} ETFs")
    print(f"[Labels] Label date range: {labels.index[0].date()} to {labels.index[-1].date()}")
    print(f"[Labels] Mean label: {labels.mean().mean():.6f}")
    print(f"[Labels] Std label: {labels.std().mean():.6f}")

    return labels


def align_labels_features(
    labels: pd.DataFrame,
    features: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align labels and features to ensure proper matching.

    Args:
        labels: Labels DataFrame (date x ETF)
        features: Features DataFrame (date, ETF) MultiIndex

    Returns:
        Tuple of (aligned_labels, aligned_features)
    """
    # Find common dates
    label_dates = labels.index
    feature_dates = features.index.get_level_values(0).unique()

    common_dates = label_dates.intersection(feature_dates)

    # Align labels
    aligned_labels = labels.loc[common_dates]

    # Align features
    aligned_features = features.loc[common_dates]

    print(f"[Alignment] Aligned {len(common_dates)} dates")

    return aligned_labels, aligned_features


def get_training_labels(
    labels: pd.DataFrame,
    train_dates: pd.DatetimeIndex
) -> pd.Series:
    """
    Get labels in long format for training.

    Args:
        labels: Labels DataFrame (date x ETF)
        train_dates: Training dates

    Returns:
        Series with (date, ETF) MultiIndex
    """
    train_labels = labels.loc[labels.index.isin(train_dates)]

    # Stack to long format
    train_labels_long = train_labels.stack()
    train_labels_long.index.names = ['date', 'etf']

    return train_labels_long
