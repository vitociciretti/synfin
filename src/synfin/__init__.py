"""SynFin: Synthetic Financial Time-Series Simulator.

A modular, high-performance Monte Carlo simulator for realistic
financial return series with controllable stylized facts.
"""

__version__ = "0.1.0"

from synfin.config import (
    CommonJumpConfig,
    CopulaConfig,
    CorrelationShockConfig,
    FactorModelConfig,
    InnovationConfig,
    JumpConfig,
    MeanConfig,
    PortfolioConfig,
    RegimeConfig,
    UnivariateConfig,
    ValidationConfig,
    VolatilityConfig,
)
from synfin.core.engine import UnivariateEngine
from synfin.core.portfolio_engine import PortfolioEngine
from synfin.core.result import PortfolioResult, UnivariateResult
from synfin.validation.report import ValidationPipeline, ValidationReport
from synfin.visualization.dashboard import Dashboard
from synfin.presets import (
    gaussian_baseline,
    equity_calm,
    equity_crisis,
    regime_switching,
    multi_asset,
    stressed_portfolio,
    default_validation,
    full_validation,
)
from synfin.calibration import Calibrator, CalibrationResult

__all__ = [
    # Config
    "UnivariateConfig",
    "PortfolioConfig",
    "InnovationConfig",
    "VolatilityConfig",
    "MeanConfig",
    "RegimeConfig",
    "JumpConfig",
    "CopulaConfig",
    "CorrelationShockConfig",
    "CommonJumpConfig",
    "FactorModelConfig",
    "ValidationConfig",
    # Engines & results
    "UnivariateEngine",
    "PortfolioEngine",
    "UnivariateResult",
    "PortfolioResult",
    # Validation & visualization
    "ValidationPipeline",
    "ValidationReport",
    "Dashboard",
    # Presets
    "gaussian_baseline",
    "equity_calm",
    "equity_crisis",
    "regime_switching",
    "multi_asset",
    "stressed_portfolio",
    "default_validation",
    "full_validation",
    # Calibration
    "Calibrator",
    "CalibrationResult",
]
