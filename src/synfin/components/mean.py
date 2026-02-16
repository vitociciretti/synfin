"""Conditional mean models: constant and AR(p).

AR(p):
    mu_t = c + phi_1 * r_{t-1} + ... + phi_p * r_{t-p}
"""

from __future__ import annotations

import numpy as np

from synfin.config import MeanConfig
from synfin.types import Float1D, Float2D


class ConstantMean:
    """Constant conditional mean: mu_t = c."""

    def __init__(self, config: MeanConfig) -> None:
        self._config = config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def conditional_mean_at(
        self, past_returns: Float2D, t: int
    ) -> Float1D:
        n_paths = past_returns.shape[1]
        return np.full(n_paths, self._config.c, dtype=np.float64)


class ARMean:
    """AR(p) conditional mean.

    For t < p, uses available lags with zero-padding for missing.
    """

    def __init__(self, config: MeanConfig) -> None:
        self._config = config
        self._phi = np.asarray(config.phi, dtype=np.float64)

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def conditional_mean_at(
        self, past_returns: Float2D, t: int
    ) -> Float1D:
        n_paths = past_returns.shape[1]
        result = np.full(n_paths, self._config.c, dtype=np.float64)
        for i, phi_i in enumerate(self._phi):
            lag_idx = t - 1 - i
            if lag_idx >= 0:
                result += phi_i * past_returns[lag_idx, :]
        return result


# ── Factory ───────────────────────────────────────────────────────────────
def create_mean(config: MeanConfig):
    """Factory: map config to mean implementation."""
    if not config.enabled or len(config.phi) == 0:
        return ConstantMean(config)
    return ARMean(config)
