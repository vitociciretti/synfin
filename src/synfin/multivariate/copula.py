"""Copula models for cross-asset dependence.

Implements Gaussian, Student-t, and Clayton copulas for generating
correlated uniform samples that are then transformed to marginal
innovations via the probability integral transform.

Gaussian copula:
    Uses Cholesky decomposition of the correlation matrix with a
    Numba-accelerated kernel for Phi^{-1}(u) -> L@z -> Phi(y).

Student-t copula:
    Generates correlated t-distributed samples via Cholesky + chi-squared
    mixing, producing heavier joint tails than the Gaussian copula.

Clayton copula:
    An Archimedean copula with lower-tail dependence, parameterised by
    theta > 0.  Uses the gamma-frailty sampling method.  Note: the
    Clayton copula has its own dependence structure (via theta) and does
    not use a correlation matrix.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy import stats

from synfin.config import CopulaConfig
from synfin.types import Float2D, CopulaType
from synfin._numerics.copula_kernel import gaussian_copula_sample


class BaseCopula(ABC):
    """Abstract base class for copula models."""

    @abstractmethod
    def sample(
        self, n_assets: int, n_samples: int, rng: np.random.Generator
    ) -> Float2D:
        """Generate correlated uniform samples.

        Parameters
        ----------
        n_assets : int
            Number of marginals (N).
        n_samples : int
            Number of joint samples (T * M).
        rng : Generator
            NumPy random generator.

        Returns
        -------
        Float2D
            ``(n_assets, n_samples)`` array of correlated uniforms in (0, 1).
        """
        ...


class GaussianCopula(BaseCopula):
    """Gaussian copula using Cholesky decomposition.

    Delegates to the Numba-accelerated ``gaussian_copula_sample`` kernel
    for the Phi^{-1} -> L@z -> Phi pipeline.

    Parameters
    ----------
    correlation_matrix : ndarray, shape (N, N)
        Positive-definite correlation matrix.
    """

    def __init__(self, correlation_matrix: np.ndarray) -> None:
        self._R = correlation_matrix
        self._L = np.linalg.cholesky(correlation_matrix)

    def sample(
        self, n_assets: int, n_samples: int, rng: np.random.Generator
    ) -> Float2D:
        u = rng.random((n_assets, n_samples))
        u = np.clip(u, 1e-10, 1.0 - 1e-10)
        return gaussian_copula_sample(self._L, u)


class StudentTCopula(BaseCopula):
    """Student-t copula with heavier joint tails.

    Generates correlated samples by:
    1. Drawing z ~ N(0, I) and applying Cholesky: y = L @ z
    2. Drawing chi-squared: c ~ chi2(dof)
    3. Mixing: t = y / sqrt(c / dof)
    4. Applying marginal t CDF: u = t_cdf(t, dof)

    Parameters
    ----------
    correlation_matrix : ndarray, shape (N, N)
        Positive-definite correlation matrix.
    dof : float
        Degrees of freedom (controls tail heaviness).
    """

    def __init__(self, correlation_matrix: np.ndarray, dof: float) -> None:
        self._R = correlation_matrix
        self._dof = dof
        self._L = np.linalg.cholesky(correlation_matrix)

    def sample(
        self, n_assets: int, n_samples: int, rng: np.random.Generator
    ) -> Float2D:
        dof = self._dof
        z = rng.standard_normal((n_assets, n_samples))
        y = self._L @ z
        c2 = rng.chisquare(dof, size=n_samples)
        w = np.sqrt(c2 / dof)
        ts = y / w[np.newaxis, :]
        r = stats.t.cdf(ts, dof)
        return np.clip(r, 1e-10, 1.0 - 1e-10)


class ClaytonCopula(BaseCopula):
    """Clayton (Archimedean) copula with lower-tail dependence.

    Uses the gamma-frailty sampling method:
    1. Draw V ~ Gamma(1/theta, 1)
    2. Draw X_i ~ Exp(1) independently for each marginal
    3. Compute U_i = (1 + X_i / V)^{-1/theta}

    Note: This copula does not use a correlation matrix; dependence
    is controlled entirely by the ``theta`` parameter.

    Parameters
    ----------
    theta : float
        Dependence parameter (theta > 0; higher = stronger dependence).
    n_assets : int
        Number of marginals.
    """

    def __init__(self, theta: float, n_assets: int) -> None:
        self._theta = theta
        self._n_assets = n_assets

    def sample(
        self, n_assets: int, n_samples: int, rng: np.random.Generator
    ) -> Float2D:
        th = self._theta
        V = rng.gamma(1.0 / th, 1.0, size=n_samples)
        X = rng.exponential(1.0, size=(n_assets, n_samples))
        r = (1.0 + X / V[np.newaxis, :]) ** (-1.0 / th)
        return np.clip(r, 1e-10, 1.0 - 1e-10)


def create_copula(
    config: CopulaConfig, correlation_matrix: np.ndarray
) -> BaseCopula:
    """Factory: create a copula instance from config.

    Parameters
    ----------
    config : CopulaConfig
        Copula configuration.
    correlation_matrix : ndarray, shape (N, N)
        Correlation matrix (used by Gaussian and Student-t copulas).

    Returns
    -------
    BaseCopula
        Configured copula instance.
    """
    if config.copula_type == CopulaType.GAUSSIAN:
        return GaussianCopula(correlation_matrix)
    elif config.copula_type == CopulaType.STUDENT_T:
        return StudentTCopula(correlation_matrix, config.dof)
    elif config.copula_type == CopulaType.CLAYTON:
        return ClaytonCopula(config.theta, correlation_matrix.shape[0])
    raise ValueError(f"Unknown copula: {config.copula_type}")
