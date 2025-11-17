"""
PDF reporting module for cross-sectional momentum strategy.

Generates professional PDF reports with:
- Performance summary tables
- Equity curves
- Drawdown charts
- Returns distribution
- Rolling metrics
- Configuration details

Reuses patterns from alpha_signals/utils/reporting.py.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle,
    PageBreak,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from ..backtest.performance_metrics import PerformanceCalculator


class StrategyReporter:
    """Generate comprehensive PDF reports for strategy backtests."""

    def __init__(self, output_dir: Path, strategy_name: str = "CrossSecMom"):
        """
        Initialize reporter.

        Args:
            output_dir: Directory to save charts and reports
            strategy_name: Name of the strategy for titles
        """
        self.output_dir = Path(output_dir)
        self.strategy_name = strategy_name
        self.charts_dir = self.output_dir / "charts"
        self.charts_dir.mkdir(parents=True, exist_ok=True)

    def generate_charts(
        self,
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        weights: Optional[pd.DataFrame] = None,
    ) -> List[str]:
        """
        Generate and save all charts.

        Args:
            returns: Strategy returns series
            benchmark_returns: Optional benchmark returns for comparison
            weights: Optional weights DataFrame for allocation analysis

        Returns:
            List of chart file paths
        """
        chart_paths = []

        # 1. Equity curves
        chart_paths.append(self._plot_equity_curves(returns, benchmark_returns))

        # 2. Drawdown chart
        chart_paths.append(self._plot_drawdown(returns))

        # 3. Returns distribution
        chart_paths.append(self._plot_returns_histogram(returns))

        # 4. Rolling Sharpe
        chart_paths.append(self._plot_rolling_sharpe(returns))

        # 5. Monthly returns heatmap
        chart_paths.append(self._plot_monthly_returns(returns))

        # 6. Allocation history (if weights provided)
        if weights is not None:
            chart_paths.append(self._plot_allocation_history(weights))

        return chart_paths

    def _plot_equity_curves(
        self,
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
    ) -> str:
        """Plot equity curves with optional benchmark comparison."""
        plt.figure(figsize=(12, 6))

        # Strategy equity curve
        cum_returns = (1 + returns).cumprod()
        plt.plot(cum_returns.index, cum_returns.values,
                label=self.strategy_name, linewidth=2)

        # Benchmark if provided
        if benchmark_returns is not None:
            bench_cum = (1 + benchmark_returns.reindex(returns.index).fillna(0)).cumprod()
            plt.plot(bench_cum.index, bench_cum.values,
                    label="Benchmark", linewidth=1.5, alpha=0.7)

        plt.title(f"{self.strategy_name} - Equity Curve", fontsize=14, fontweight='bold')
        plt.xlabel("Date")
        plt.ylabel("Cumulative Return (1 = 100%)")
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        path = self.charts_dir / "equity_curve.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()

        return str(path)

    def _plot_drawdown(self, returns: pd.Series) -> str:
        """Plot drawdown chart."""
        plt.figure(figsize=(12, 4))

        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.cummax()
        drawdown = (cum_returns / running_max) - 1

        plt.fill_between(drawdown.index, drawdown.values, 0,
                        alpha=0.3, color='red', label='Drawdown')
        plt.plot(drawdown.index, drawdown.values,
                color='red', linewidth=1.5)

        plt.title(f"{self.strategy_name} - Drawdown", fontsize=14, fontweight='bold')
        plt.xlabel("Date")
        plt.ylabel("Drawdown")
        plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        path = self.charts_dir / "drawdown.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()

        return str(path)

    def _plot_returns_histogram(self, returns: pd.Series) -> str:
        """Plot returns distribution histogram."""
        plt.figure(figsize=(12, 6))

        # Filter out zero returns for cleaner visualization
        ret_clean = returns[returns != 0].dropna()

        if len(ret_clean) > 0:
            plt.hist(ret_clean.values, bins=50, alpha=0.7,
                    edgecolor='black', color='steelblue')

            # Add mean and median lines
            mean_ret = ret_clean.mean()
            median_ret = ret_clean.median()

            plt.axvline(mean_ret, color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {mean_ret:.4f}')
            plt.axvline(median_ret, color='green', linestyle='--', linewidth=2,
                       label=f'Median: {median_ret:.4f}')

            # Add distribution stats
            skew = ret_clean.skew()
            kurt = ret_clean.kurtosis()

            stats_text = f'Skew: {skew:.2f}\nKurtosis: {kurt:.2f}'
            plt.text(0.02, 0.98, stats_text,
                    transform=plt.gca().transAxes,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.title(f"{self.strategy_name} - Returns Distribution",
                 fontsize=14, fontweight='bold')
        plt.xlabel("Daily Return")
        plt.ylabel("Frequency")
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        path = self.charts_dir / "returns_histogram.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()

        return str(path)

    def _plot_rolling_sharpe(
        self,
        returns: pd.Series,
        window: int = 63,  # ~3 months
    ) -> str:
        """Plot rolling Sharpe ratio."""
        plt.figure(figsize=(12, 5))

        rolling_mean = returns.rolling(window).mean() * 252
        rolling_std = returns.rolling(window).std() * np.sqrt(252)
        rolling_sharpe = rolling_mean / rolling_std

        plt.plot(rolling_sharpe.index, rolling_sharpe.values,
                linewidth=1.5, color='steelblue')
        plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        plt.axhline(y=1, color='green', linestyle='--', linewidth=1, alpha=0.5)
        plt.axhline(y=2, color='darkgreen', linestyle='--', linewidth=1, alpha=0.5)

        plt.title(f"{self.strategy_name} - Rolling Sharpe Ratio ({window}-day)",
                 fontsize=14, fontweight='bold')
        plt.xlabel("Date")
        plt.ylabel("Sharpe Ratio")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        path = self.charts_dir / "rolling_sharpe.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()

        return str(path)

    def _plot_monthly_returns(self, returns: pd.Series) -> str:
        """Plot monthly returns heatmap."""
        # Create monthly returns table
        monthly_rets = returns.resample('ME').apply(lambda x: (1 + x).prod() - 1)

        if len(monthly_rets) == 0:
            # Create empty placeholder
            plt.figure(figsize=(14, 8))
            plt.text(0.5, 0.5, 'Insufficient data for monthly returns',
                    ha='center', va='center', fontsize=14)
            plt.axis('off')
        else:
            # Pivot to year x month format
            monthly_rets.index = pd.to_datetime(monthly_rets.index)
            pivot_table = monthly_rets.to_frame('returns')
            pivot_table['year'] = pivot_table.index.year
            pivot_table['month'] = pivot_table.index.month
            pivot = pivot_table.pivot_table(
                values='returns',
                index='year',
                columns='month',
                aggfunc='first'
            )

            # Plot heatmap
            fig, ax = plt.subplots(figsize=(14, max(6, len(pivot) * 0.4)))

            # Color map: red for negative, green for positive
            im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto',
                          vmin=-0.1, vmax=0.1)

            # Set ticks
            ax.set_xticks(np.arange(len(pivot.columns)))
            ax.set_yticks(np.arange(len(pivot.index)))
            ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
            ax.set_yticklabels(pivot.index)

            # Add values in cells
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    val = pivot.iloc[i, j]
                    if not pd.isna(val):
                        text = ax.text(j, i, f'{val*100:.1f}%',
                                     ha="center", va="center",
                                     color="black" if abs(val) < 0.05 else "white",
                                     fontsize=8)

            ax.set_title(f"{self.strategy_name} - Monthly Returns Heatmap",
                        fontsize=14, fontweight='bold', pad=20)
            fig.colorbar(im, ax=ax, label='Monthly Return', format=PercentFormatter(xmax=1.0))

        plt.tight_layout()

        path = self.charts_dir / "monthly_returns.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()

        return str(path)

    def _plot_allocation_history(self, weights: pd.DataFrame) -> str:
        """Plot allocation history over time."""
        plt.figure(figsize=(14, 6))

        # Plot stacked area chart
        ax = weights.plot.area(stacked=True, alpha=0.7, figsize=(14, 6))

        plt.title(f"{self.strategy_name} - Allocation History", fontsize=14, fontweight='bold')
        plt.xlabel("Date")
        plt.ylabel("Weight")
        plt.legend(loc='upper left', bbox_to_anchor=(1, 1), ncol=1, fontsize=8)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        path = self.charts_dir / "allocation_history.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()

        return str(path)

    def generate_pdf_report(
        self,
        returns: pd.Series,
        metrics_df: pd.DataFrame,
        config: Dict,
        chart_paths: List[str],
        benchmark_returns: Optional[pd.Series] = None,
    ) -> str:
        """
        Generate comprehensive PDF report.

        Args:
            returns: Strategy returns series
            metrics_df: Performance metrics DataFrame
            config: Configuration dictionary
            chart_paths: List of chart file paths
            benchmark_returns: Optional benchmark returns

        Returns:
            Path to generated PDF report
        """
        report_path = self.output_dir / f"{self.strategy_name.lower().replace(' ', '_')}_report.pdf"

        styles = getSampleStyleSheet()
        doc = SimpleDocTemplate(str(report_path), pagesize=A4)

        flow = []

        # Title page
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Title'],
            fontSize=16,
            spaceAfter=20
        )
        flow.append(Paragraph(
            f"{self.strategy_name} - Performance Report",
            title_style
        ))
        flow.append(Spacer(1, 12))

        # Report metadata
        timestamp = pd.Timestamp.now()
        flow.append(Paragraph(
            f"<b>Report Generated:</b> {timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
            styles["Normal"]
        ))
        flow.append(Paragraph(
            f"<b>Analysis Period:</b> {returns.index[0].strftime('%Y-%m-%d')} to {returns.index[-1].strftime('%Y-%m-%d')} ({len(returns)} days)",
            styles["Normal"]
        ))
        flow.append(Spacer(1, 20))

        # Configuration section
        flow.append(Paragraph("Configuration", styles["Heading2"]))
        flow.append(Spacer(1, 6))

        config_lines = []
        for k, v in config.items():
            if isinstance(v, (dict, list)):
                v_str = str(v)[:100] + '...' if len(str(v)) > 100 else str(v)
            else:
                v_str = str(v)
            config_lines.append(f"<b>{k}:</b> {v_str}")
        config_text = "<br/>".join(config_lines)
        flow.append(Paragraph(config_text, styles["Normal"]))
        flow.append(Spacer(1, 20))

        # Performance summary
        flow.append(Paragraph("Performance Summary", styles["Heading2"]))
        flow.append(Spacer(1, 6))

        # Create performance table
        if benchmark_returns is not None:
            from ..backtest.performance_metrics import PerformanceCalculator
            calc = PerformanceCalculator()
            bench_metrics = calc.calculate_all_metrics(benchmark_returns)

            table_data = [["Metric", "Strategy", "Benchmark"]]

            for metric_name in metrics_df.index:
                strat_value = metrics_df.loc[metric_name].iloc[0]

                if hasattr(bench_metrics, metric_name):
                    bench_value = getattr(bench_metrics, metric_name)
                else:
                    bench_value = np.nan

                # Format values
                if pd.isna(strat_value):
                    strat_formatted = "N/A"
                elif metric_name in ['sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'profit_factor']:
                    strat_formatted = f"{strat_value:.2f}"
                elif metric_name in ['cagr', 'volatility', 'max_drawdown', 'avg_drawdown', 'win_rate', 'total_return']:
                    strat_formatted = f"{strat_value*100:.2f}%" if abs(strat_value) < 10 else f"{strat_value:.2f}"
                else:
                    strat_formatted = f"{strat_value:.4f}"

                if pd.isna(bench_value):
                    bench_formatted = "N/A"
                elif metric_name in ['sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'profit_factor']:
                    bench_formatted = f"{bench_value:.2f}"
                elif metric_name in ['cagr', 'volatility', 'max_drawdown', 'avg_drawdown', 'win_rate', 'total_return']:
                    bench_formatted = f"{bench_value*100:.2f}%" if abs(bench_value) < 10 else f"{bench_value:.2f}"
                else:
                    bench_formatted = f"{bench_value:.4f}"

                display_name = metric_name.replace('_', ' ').title()
                table_data.append([display_name, strat_formatted, bench_formatted])

            tbl = Table(table_data, hAlign="LEFT", colWidths=[200, 125, 125])
            tbl.setStyle(TableStyle([
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                ('FONT', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('ALIGN', (1, 1), (-1, -1), 'RIGHT'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ]))
        else:
            table_data = [["Metric", "Value"]]

            for metric_name, value in metrics_df.iloc[:, 0].items():
                if pd.isna(value):
                    formatted_value = "N/A"
                elif metric_name in ['sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'profit_factor']:
                    formatted_value = f"{value:.2f}"
                elif metric_name in ['cagr', 'volatility', 'max_drawdown', 'avg_drawdown', 'win_rate', 'total_return']:
                    formatted_value = f"{value*100:.2f}%" if abs(value) < 10 else f"{value:.2f}"
                else:
                    formatted_value = f"{value:.4f}"

                display_name = metric_name.replace('_', ' ').title()
                table_data.append([display_name, formatted_value])

            tbl = Table(table_data, hAlign="LEFT", colWidths=[300, 150])
            tbl.setStyle(TableStyle([
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                ('FONT', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('ALIGN', (1, 1), (1, -1), 'RIGHT'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ]))

        flow.append(tbl)
        flow.append(PageBreak())

        # Charts section
        flow.append(Paragraph("Performance Charts", styles["Heading2"]))
        flow.append(Spacer(1, 12))

        for chart_path in chart_paths:
            if os.path.exists(chart_path):
                chart_name = os.path.basename(chart_path).replace('_', ' ').replace('.png', '').title()
                flow.append(Paragraph(chart_name, styles["Heading3"]))
                flow.append(Spacer(1, 6))

                img = Image(chart_path, width=480, height=280)
                flow.append(img)
                flow.append(Spacer(1, 12))

        # Build PDF
        doc.build(flow)

        return str(report_path)

    def generate_full_report(
        self,
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        weights: Optional[pd.DataFrame] = None,
        config: Optional[Dict] = None,
    ) -> Tuple[str, pd.DataFrame]:
        """
        Generate complete report with charts and PDF.

        Args:
            returns: Strategy returns series
            benchmark_returns: Optional benchmark returns
            weights: Optional weights DataFrame
            config: Strategy configuration

        Returns:
            Tuple of (pdf_path, metrics_df)
        """
        from ..backtest.performance_metrics import PerformanceCalculator

        # Calculate performance metrics
        calc = PerformanceCalculator()
        metrics = calc.calculate_all_metrics(returns)
        metrics_df = pd.DataFrame([metrics.__dict__]).T
        metrics_df.columns = [self.strategy_name]

        # Generate charts
        chart_paths = self.generate_charts(
            returns,
            benchmark_returns,
            weights
        )

        # Prepare config for display
        if config is None:
            config = {"strategy": self.strategy_name}

        # Generate PDF
        pdf_path = self.generate_pdf_report(
            returns,
            metrics_df,
            config,
            chart_paths,
            benchmark_returns
        )

        return pdf_path, metrics_df
