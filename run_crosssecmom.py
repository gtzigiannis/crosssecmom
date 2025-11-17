#!/usr/bin/env python3
"""
Main runner script for cross-sectional momentum strategy.

This script orchestrates the entire backtesting pipeline:
1. Load configuration
2. Run walk-forward backtest
3. Compute benchmarks
4. Calculate performance metrics
5. Generate PDF report
"""

import sys
from pathlib import Path
import argparse
import pandas as pd

# Add parent directory to path for imports to support both direct and module execution
script_dir = Path(__file__).parent
parent_dir = script_dir.parent.parent.parent  # Navigate to morias root
sys.path.insert(0, str(parent_dir))

try:
    # Try relative imports first (when run as module)
    from .utils.config import load_config
    from .backtest.walkforward import WalkForwardBacktest
    from .backtest.benchmarks import compute_all_benchmarks
    from .backtest.performance_metrics import PerformanceCalculator
    from .utils.reporting import StrategyReporter
    from .portfolio.transaction_costs import (
        apply_transaction_costs,
        calculate_trading_metrics
    )
except ImportError:
    # Fall back to absolute imports (when run directly)
    from Quant.strategies.crosssecmom.utils.config import load_config
    from Quant.strategies.crosssecmom.backtest.walkforward import WalkForwardBacktest
    from Quant.strategies.crosssecmom.backtest.benchmarks import compute_all_benchmarks
    from Quant.strategies.crosssecmom.backtest.performance_metrics import PerformanceCalculator
    from Quant.strategies.crosssecmom.utils.reporting import StrategyReporter
    from Quant.strategies.crosssecmom.portfolio.transaction_costs import (
        apply_transaction_costs,
        calculate_trading_metrics
    )


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Run cross-sectional momentum strategy backtest')
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to configuration file (default: search standard locations)'
    )
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("CROSS-SECTIONAL MOMENTUM STRATEGY")
    print("=" * 70 + "\n")

    # Load configuration
    print("Loading configuration...")
    if args.config:
        config = load_config(Path(args.config))
    else:
        config = load_config()

    print(f"  Universe: {len(config.data.universe)} ETFs")
    print(f"  Date range: {config.data.start_date} to {config.data.end_date or 'today'}")
    print(f"  Base K: {config.portfolio.base_k}")
    print(f"  Walk-forward: {config.walk_forward.train_years}Y train / {config.walk_forward.test_years}Y test")

    # Create output directory
    config.output.results_dir.mkdir(parents=True, exist_ok=True)

    # Initialize and run backtest
    print("\nInitializing backtest engine...")
    backtest = WalkForwardBacktest(config, verbose=True)

    print("\nRunning walk-forward backtest...")
    results = backtest.run()

    oos_returns = results['oos_returns']
    oos_weights = results['oos_weights']
    prices = results['prices']
    returns = results['returns']

    if len(oos_returns) == 0:
        print("\n[ERROR] No OOS returns generated. Backtest failed.")
        return

    print(f"\n[SUCCESS] Backtest completed: {len(oos_returns)} OOS days")

    # Apply transaction costs
    print("\nApplying transaction costs...")
    cost_bps = config.portfolio.transaction_costs['cost_bps']

    if len(oos_weights) > 0:
        # Align returns history with weights
        returns_aligned = returns.reindex(oos_weights.index)

        oos_returns_net = apply_transaction_costs(
            portfolio_returns=oos_returns,
            weights_history=oos_weights,
            returns_history=returns_aligned,
            cost_bps=cost_bps
        )

        # Calculate trading metrics
        trading_metrics = calculate_trading_metrics(oos_weights, returns_aligned)

        print(f"  Avg daily turnover: {trading_metrics['avg_daily_turnover']:.2%}")
        print(f"  Avg # positions: {trading_metrics['avg_n_positions']:.1f}")
        print(f"  Avg invested: {trading_metrics['avg_invested_pct']:.1%}")
    else:
        oos_returns_net = oos_returns
        trading_metrics = {}

    # Compute benchmarks
    print("\nComputing benchmarks...")
    # Align benchmark data with OOS period
    bench_prices = prices.loc[oos_returns.index[0]:oos_returns.index[-1]]
    bench_returns = returns.loc[oos_returns.index[0]:oos_returns.index[-1]]

    benchmarks = compute_all_benchmarks(bench_prices, bench_returns)

    # Calculate performance metrics
    print("\nCalculating performance metrics...")
    calc = PerformanceCalculator(
        risk_free_rate=config.metrics.risk_free_rate,
        trading_days_per_year=config.metrics.trading_days_per_year
    )

    # Compare all strategies
    all_strategies = {
        'CrossSecMom (Gross)': oos_returns,
        'CrossSecMom (Net)': oos_returns_net,
    }
    all_strategies.update(benchmarks)

    metrics_comparison = calc.print_comparison(all_strategies)

    # Save results
    print("\nSaving results...")
    results_dir = config.output.results_dir

    # Save returns
    if config.output.save_daily_returns:
        oos_returns_net.to_csv(results_dir / "oos_returns_net.csv")
        print(f"  Saved: oos_returns_net.csv")

    # Save positions
    if config.output.save_positions and len(oos_weights) > 0:
        oos_weights.to_csv(results_dir / "oos_positions.csv")
        print(f"  Saved: oos_positions.csv")

    # Save metrics comparison
    metrics_comparison.to_csv(results_dir / "performance_metrics.csv")
    print(f"  Saved: performance_metrics.csv")

    # Generate PDF report
    if config.output.generate_pdf_report:
        print("\nGenerating PDF report...")

        reporter = StrategyReporter(
            output_dir=results_dir,
            strategy_name="Cross-Sectional Momentum"
        )

        # Use equal weight benchmark for comparison
        benchmark_returns = benchmarks.get('Equal Weight', None)

        pdf_path, metrics_df = reporter.generate_full_report(
            returns=oos_returns_net,
            benchmark_returns=benchmark_returns,
            weights=oos_weights,
            config={
                'universe_size': len(config.data.universe),
                'base_k': config.portfolio.base_k,
                'forecast_horizon': config.labels.forecast_horizon,
                'train_years': config.walk_forward.train_years,
                'test_years': config.walk_forward.test_years,
                'l1_ratio_grid': config.model.hyperparam_grid['l1_ratio'],
                'alpha_grid': config.model.hyperparam_grid['alpha'],
                'transaction_cost_bps': cost_bps
            }
        )

        print(f"  PDF report generated: {pdf_path}")

    print("\n" + "=" * 70)
    print("BACKTEST COMPLETE")
    print("=" * 70)
    print(f"\nResults saved to: {results_dir}")
    print("\nKey metrics (Net of Costs):")

    net_metrics = calc.calculate_all_metrics(oos_returns_net)
    print(f"  Sharpe Ratio: {net_metrics.sharpe_ratio:.2f}")
    print(f"  CAGR: {net_metrics.cagr*100:.1f}%")
    print(f"  Max Drawdown: {net_metrics.max_drawdown*100:.1f}%")
    print(f"  Calmar Ratio: {net_metrics.calmar_ratio:.2f}")
    print(f"  Win Rate: {net_metrics.win_rate*100:.1f}%")

    if trading_metrics:
        print(f"\nTrading metrics:")
        print(f"  Avg daily turnover: {trading_metrics['avg_daily_turnover']:.2%}")
        print(f"  Avg # positions: {trading_metrics['avg_n_positions']:.1f}")

    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
