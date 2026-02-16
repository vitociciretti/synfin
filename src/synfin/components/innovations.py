"""Innovation (noise) distributions: Gaussian and Hansen's skewed-t.

Hansen (1994) parameterisation:
    nu > 2  : degrees of freedom (controls tail heaviness)
    lam in (-1, 1) : skewness parameter (0 = symmetric)

The distribution is standardised to mean = 0, variance = 1.
"""

from __future__ import annotations

import numpy as np
from scipy import special, stats

from synfin.config import InnovationConfig
from synfin.types import InnovationType, Float1D, Float2D


# ── Gaussian ──────────────────────────────────────────────────────────────
class GaussianInnovation:
    """Standard Gaussian innovations (fallback / null model)."""

    def __init__(self, config: InnovationConfig) -> None:
        self._config = config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def sample(
        self, n_steps: int, n_paths: int, rng: np.random.Generator
    ) -> Float2D:
        return rng.standard_normal((n_steps, n_paths))

    def log_pdf(self, x: Float1D) -> Float1D:
        return stats.norm.logpdf(x)

    def ppf(self, u: Float2D) -> Float2D:
        return stats.norm.ppf(u)

    def cdf(self, x: Float1D) -> Float1D:
        return stats.norm.cdf(x)


# ── Hansen's skewed-t ─────────────────────────────────────────────────────
class SkewedTInnovation:
    """Hansen (1994) skewed Student-t distribution.

    The density is piecewise:
        f(z) = { bc(1 + 1/(nu-2) * ((bz+a)/(1-lam))^2)^{-(nu+1)/2}  if z < -a/b
               { bc(1 + 1/(nu-2) * ((bz+a)/(1+lam))^2)^{-(nu+1)/2}  if z >= -a/b

    where a, b, c are normalising constants.
    """

    def __init__(self, config: InnovationConfig) -> None:
        self._config = config
        self._nu = config.nu
        self._lam = config.lam
        self._a, self._b, self._c = self._hansen_constants(
            self._nu, self._lam
        )
        # Scale correction: scipy's t(nu) has variance nu/(nu-2),
        # but Hansen's kernel uses (nu-2) so quantiles need this factor.
        self._eta = np.sqrt((self._nu - 2) / self._nu)

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @staticmethod
    def _hansen_constants(
        nu: float, lam: float
    ) -> tuple[float, float, float]:
        """Compute Hansen's (a, b, c) normalising constants."""
        c = float(
            special.gamma((nu + 1) / 2)
            / (
                np.sqrt(np.pi * (nu - 2))
                * special.gamma(nu / 2)
            )
        )
        a = 4 * lam * c * (nu - 2) / (nu - 1)
        b = np.sqrt(1 + 3 * lam * lam - a * a)
        return a, b, c

    def sample(
        self, n_steps: int, n_paths: int, rng: np.random.Generator
    ) -> Float2D:
        """Sample via CDF inversion of the two-piece t distribution."""
        u = rng.random((n_steps, n_paths))
        return self.ppf(u)

    def log_pdf(self, x: Float1D) -> Float1D:
        """Log density of the Hansen skewed-t."""
        nu, lam = self._nu, self._lam
        a, b, c = self._a, self._b, self._c
        y = b * x + a

        log_bc = np.log(b) + np.log(c)
        result = np.empty_like(x)
        neg = y < 0
        pos = ~neg

        # Left piece
        s_neg = y[neg] / (1 - lam)
        result[neg] = log_bc - ((nu + 1) / 2) * np.log(
            1 + s_neg * s_neg / (nu - 2)
        )

        # Right piece
        s_pos = y[pos] / (1 + lam)
        result[pos] = log_bc - ((nu + 1) / 2) * np.log(
            1 + s_pos * s_pos / (nu - 2)
        )

        return result

    def ppf(self, u: Float2D) -> Float2D:
        """Percent-point function (inverse CDF) for copula marginal inversion.

        ``scipy.stats.t.ppf`` returns quantiles of the standard t with
        variance ``nu/(nu-2)``.  Hansen's kernel normalises with ``(nu-2)``
        instead of ``nu``, so the raw quantiles must be scaled by
        ``eta = sqrt((nu-2)/nu)`` before applying the skew transform.
        """
        nu, lam = self._nu, self._lam
        a, b, eta = self._a, self._b, self._eta

        result = np.empty_like(u)
        left_prob = (1 - lam) / 2

        left_mask = u < left_prob
        right_mask = ~left_mask

        # Left tail
        p_left = u[left_mask] / (1 - lam)
        result[left_mask] = (
            stats.t.ppf(p_left, nu) * eta * (1 - lam) - a
        ) / b

        # Right tail
        p_right = 0.5 + (u[right_mask] - left_prob) / (1 + lam)
        result[right_mask] = (
            stats.t.ppf(p_right, nu) * eta * (1 + lam) - a
        ) / b

        return result

    def cdf(self, x: Float1D) -> Float1D:
        """CDF of the Hansen skewed-t (for PIT diagnostics / QQ plots).

        Mirrors the piecewise ppf: maps standardised z to [0, 1].
        """
        nu, lam = self._nu, self._lam
        a, b, eta = self._a, self._b, self._eta

        y = b * x + a
        result = np.empty_like(x)
        left = y < 0
        right = ~left

        # Left piece: F(z) = (1 - lam) * t_cdf(y / ((1-lam)*eta), nu)
        result[left] = (1 - lam) * stats.t.cdf(
            y[left] / ((1 - lam) * eta), df=nu,
        )
        # Right piece: F(z) = (1-lam)/2 + (1+lam) * (t_cdf(y/((1+lam)*eta), nu) - 0.5)
        result[right] = (1 - lam) / 2 + (1 + lam) * (
            stats.t.cdf(y[right] / ((1 + lam) * eta), df=nu) - 0.5
        )

        return np.clip(result, 1e-10, 1 - 1e-10)


# ── Factory ───────────────────────────────────────────────────────────────
def create_innovation(config: InnovationConfig):
    """Factory: map config to innovation implementation."""
    if not config.enabled or config.distribution == InnovationType.GAUSSIAN:
        return GaussianInnovation(config)
    if config.distribution == InnovationType.SKEWED_T:
        return SkewedTInnovation(config)
    if config.distribution == InnovationType.NIG:
        raise NotImplementedError(
            "Normal-Inverse Gaussian (NIG) innovations are not yet implemented. "
            "Use GAUSSIAN or SKEWED_T."
        )
    raise ValueError(f"Unsupported innovation type: {config.distribution}")
