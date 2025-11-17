"""
Configuration Management Module for Cross-Sectional Momentum Strategy

Centralized configuration loading and validation.
All parameters loaded from crosssecmom_config.yaml.
"""

import yaml
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    """Data configuration."""
    universe: List[str]
    macro_tickers: Dict[str, str]
    start_date: str
    end_date: Optional[str]
    data_dir: Path


@dataclass
class LabelsConfig:
    """Label definition configuration."""
    forecast_horizon: int
    execution_lag: int


@dataclass
class FeaturesConfig:
    """Feature engineering configuration."""
    clip_std_multiple: float
    lookbacks: Dict[str, List[int]]
    corr_window: int
    macro_windows: Dict[str, int]
    regime: Dict[str, float]


@dataclass
class AssetTypesConfig:
    """Asset type classifications."""
    equity: List[str]
    bond: List[str]
    real_asset: List[str]
    sector: List[str]


@dataclass
class ModelConfig:
    """Model configuration - Elastic Net."""
    type: str
    hyperparam_grid: Dict[str, List[float]]
    cv: Dict[str, int]
    max_iter: int
    tol: float
    random_state: int


@dataclass
class PortfolioConfig:
    """Portfolio allocation configuration."""
    universe_size: int
    base_k: int
    alpha_min: float
    limits: Dict[str, float]
    no_trade_band: float
    transaction_costs: Dict[str, Any]


@dataclass
class RiskOverridesConfig:
    """Risk overrides configuration."""
    crash_regime: Dict[str, Any]
    meltup_regime: Dict[str, Any]


@dataclass
class WalkForwardConfig:
    """Walk-forward backtesting configuration."""
    train_years: int
    test_years: int
    slide_years: int
    min_required_days: int


@dataclass
class MetricsConfig:
    """Performance metrics configuration."""
    risk_free_rate: float
    trading_days_per_year: int
    calculate: List[str]


@dataclass
class OutputConfig:
    """Output configuration."""
    results_dir: Path
    save_formats: List[str]
    save_daily_returns: bool
    save_positions: bool
    plot_results: bool
    generate_pdf_report: bool


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str
    log_to_file: bool
    log_file: str
    log_to_console: bool


@dataclass
class Config:
    """Master configuration object for cross-sectional momentum strategy."""
    data: DataConfig
    labels: LabelsConfig
    features: FeaturesConfig
    asset_types: AssetTypesConfig
    model: ModelConfig
    portfolio: PortfolioConfig
    risk_overrides: RiskOverridesConfig
    walk_forward: WalkForwardConfig
    metrics: MetricsConfig
    output: OutputConfig
    logging: LoggingConfig

    @classmethod
    def from_yaml(cls, config_path: Path) -> 'Config':
        """Load configuration from YAML file."""
        logger.info(f"Loading configuration from {config_path}")

        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, 'r') as f:
            raw_config = yaml.safe_load(f)

        # Parse data config
        data_config = DataConfig(
            universe=raw_config['data']['universe'],
            macro_tickers=raw_config['data']['macro_tickers'],
            start_date=raw_config['data']['date_range']['start'],
            end_date=raw_config['data']['date_range']['end'],
            data_dir=Path(raw_config['data']['data_dir'])
        )

        # Parse labels config
        labels_config = LabelsConfig(
            forecast_horizon=raw_config['labels']['forecast_horizon'],
            execution_lag=raw_config['labels']['execution_lag']
        )

        # Parse features config
        features_config = FeaturesConfig(
            clip_std_multiple=raw_config['features']['clip_std_multiple'],
            lookbacks=raw_config['features']['lookbacks'],
            corr_window=raw_config['features']['corr_window'],
            macro_windows=raw_config['features']['macro_windows'],
            regime=raw_config['features']['regime']
        )

        # Parse asset types config
        asset_types_config = AssetTypesConfig(
            equity=raw_config['asset_types']['equity'],
            bond=raw_config['asset_types']['bond'],
            real_asset=raw_config['asset_types']['real_asset'],
            sector=raw_config['asset_types']['sector']
        )

        # Parse model config
        model_config = ModelConfig(
            type=raw_config['model']['type'],
            hyperparam_grid=raw_config['model']['hyperparam_grid'],
            cv=raw_config['model']['cv'],
            max_iter=raw_config['model']['max_iter'],
            tol=raw_config['model']['tol'],
            random_state=raw_config['model']['random_state']
        )

        # Parse portfolio config
        portfolio_config = PortfolioConfig(
            universe_size=raw_config['portfolio']['universe_size'],
            base_k=raw_config['portfolio']['base_k'],
            alpha_min=raw_config['portfolio']['alpha_min'],
            limits=raw_config['portfolio']['limits'],
            no_trade_band=raw_config['portfolio']['no_trade_band'],
            transaction_costs=raw_config['portfolio']['transaction_costs']
        )

        # Parse risk overrides config
        risk_overrides_config = RiskOverridesConfig(
            crash_regime=raw_config['risk_overrides']['crash_regime'],
            meltup_regime=raw_config['risk_overrides']['meltup_regime']
        )

        # Parse walk-forward config
        wf_config = WalkForwardConfig(
            train_years=raw_config['walk_forward']['train_years'],
            test_years=raw_config['walk_forward']['test_years'],
            slide_years=raw_config['walk_forward']['slide_years'],
            min_required_days=raw_config['walk_forward']['min_required_days']
        )

        # Parse metrics config
        metrics_config = MetricsConfig(
            risk_free_rate=raw_config['metrics']['risk_free_rate'],
            trading_days_per_year=raw_config['metrics']['trading_days_per_year'],
            calculate=raw_config['metrics']['calculate']
        )

        # Parse output config
        output_config = OutputConfig(
            results_dir=Path(raw_config['output']['results_dir']),
            save_formats=raw_config['output']['save_formats'],
            save_daily_returns=raw_config['output']['save_daily_returns'],
            save_positions=raw_config['output']['save_positions'],
            plot_results=raw_config['output']['plot_results'],
            generate_pdf_report=raw_config['output']['generate_pdf_report']
        )

        # Parse logging config
        logging_config = LoggingConfig(
            level=raw_config['logging']['level'],
            log_to_file=raw_config['logging']['log_to_file'],
            log_file=raw_config['logging']['log_file'],
            log_to_console=raw_config['logging']['log_to_console']
        )

        config = cls(
            data=data_config,
            labels=labels_config,
            features=features_config,
            asset_types=asset_types_config,
            model=model_config,
            portfolio=portfolio_config,
            risk_overrides=risk_overrides_config,
            walk_forward=wf_config,
            metrics=metrics_config,
            output=output_config,
            logging=logging_config
        )

        # Validate configuration
        config.validate()

        logger.info("Configuration loaded successfully")
        return config

    def validate(self) -> None:
        """Validate configuration parameters."""
        # Validate data
        if len(self.data.universe) == 0:
            raise ValueError("Universe cannot be empty")

        # Validate labels
        if self.labels.forecast_horizon < 1:
            raise ValueError("Forecast horizon must be positive")
        if self.labels.execution_lag < 0:
            raise ValueError("Execution lag cannot be negative")

        # Validate features
        if self.features.clip_std_multiple <= 0:
            raise ValueError("Clip std multiple must be positive")

        # Validate model
        if self.model.type != "elastic_net":
            raise ValueError(f"Unsupported model type: {self.model.type}")
        if len(self.model.hyperparam_grid['l1_ratio']) == 0:
            raise ValueError("l1_ratio grid cannot be empty")
        if len(self.model.hyperparam_grid['alpha']) == 0:
            raise ValueError("Alpha grid cannot be empty")

        # Validate portfolio
        if self.portfolio.base_k < 1:
            raise ValueError("base_k must be at least 1")
        if self.portfolio.base_k > self.portfolio.universe_size:
            raise ValueError("base_k cannot exceed universe_size")
        if not (0 < self.portfolio.limits['single_etf_max'] <= 1):
            raise ValueError("Single ETF max must be in (0, 1]")
        if self.portfolio.no_trade_band < 0:
            raise ValueError("No-trade band cannot be negative")

        # Validate walk-forward
        if self.walk_forward.train_years < 1:
            raise ValueError("Training years must be at least 1")
        if self.walk_forward.test_years < 1:
            raise ValueError("Test years must be at least 1")

        logger.info("Configuration validation passed")


def load_config(config_path: Optional[Path] = None) -> Config:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to crosssecmom_config.yaml. If None, searches in standard locations.

    Returns:
        Loaded and validated Config object.
    """
    if config_path is None:
        # Search for crosssecmom_config.yaml in standard locations
        search_paths = [
            Path.cwd() / 'crosssecmom_config.yaml',
            Path(__file__).parent.parent / 'crosssecmom_config.yaml',
            Path(__file__).parent / 'crosssecmom_config.yaml',
        ]

        for path in search_paths:
            if path.exists():
                config_path = path
                logger.info(f"Found config at: {config_path}")
                break

        if config_path is None:
            raise FileNotFoundError(
                "crosssecmom_config.yaml not found. Searched in: " +
                ", ".join(str(p) for p in search_paths)
            )

    return Config.from_yaml(config_path)
