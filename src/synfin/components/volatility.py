"""Conditional volatility models: constant and GJR-GARCH(1,1).

GJR-GARCH(1,1) — Glosten, Jagannathan, Runkle (1993):
    sigma^2_t = omega + (alpha + gamma * I[z_{t-1} < 0]) * sigma^2_{t-1} * z^2_{t-1}
                + beta * sigma^2_{t-1}

where z_t are standardised innovations.
"""

from __future__ import annotations

import numpy as np

from synfin.config import VolatilityConfig
from synfin.types import VolatilityType, Float2D


class ConstantVolatility:
    """Constant volatility (sigma_t = sigma_constant for all t)."""

    def __init__(self, config: VolatilityConfig) -> None:
        self._config = config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def simulate(self, innovations: Float2D, sigma0: float) -> Float2D:
        return np.full_like(innovations, self._config.sigma_constant)


class GJRGARCHVolatility:
    """GJR-GARCH(1,1) conditional volatility.

    Delegates the inner recursion to a Numba kernel for performance.
    """

    def __init__(self, config: VolatilityConfig) -> None:
        self._config = config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def simulate(self, innovations: Float2D, sigma0: float) -> Float2D:
        """Compute conditional volatility from standardised innovations.

        Parameters
        ----------
        innovations : Float2D
            ``(T, M)`` standardised innovations z_t.
        sigma0 : float
            Initial volatility (NOT variance — will be squared internally).
        """
        from synfin._numerics.garch_kernel import gjr_garch_loop

        n_steps, n_paths = innovations.shape
        sigma2 = np.empty((n_steps, n_paths), dtype=np.float64)
        gjr_garch_loop(
            innovations,
            sigma2,
            self._config.omega,
            self._config.alpha,
            self._config.beta,
            self._config.gamma,
            sigma0 ** 2,
        )
        return np.sqrt(sigma2)


# ── Factory ───────────────────────────────────────────────────────────────
def create_volatility(config: VolatilityConfig):
    """Factory: map config to volatility implementation."""
    if not config.enabled or config.model == VolatilityType.CONSTANT:
        return ConstantVolatility(config)
    if config.model == VolatilityType.GJR_GARCH:
        return GJRGARCHVolatility(config)
    if config.model == VolatilityType.EGARCH:
        raise NotImplementedError(
            "EGARCH volatility is not yet implemented. "
            "Use CONSTANT or GJR_GARCH."
        )
    raise ValueError(f"Unsupported volatility model: {config.model}")
