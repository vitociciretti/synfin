"""Multivariate simulation: copulas, correlation, shocks, factor models."""

from synfin.multivariate.correlation import CorrelationMatrix
from synfin.multivariate.shock import CorrelationShock
from synfin.multivariate.copula import create_copula
from synfin.multivariate.common_jumps import CommonJumpGenerator
from synfin.multivariate.factor_model import FactorModel

__all__ = [
    "CorrelationMatrix",
    "CorrelationShock",
    "create_copula",
    "CommonJumpGenerator",
    "FactorModel",
]
