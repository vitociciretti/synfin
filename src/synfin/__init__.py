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
from synfin.core.result import PortfolioResult, UnivariateResult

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
    # Engine & results
    "UnivariateEngine",
    "UnivariateResult",
    "PortfolioResult",
]
