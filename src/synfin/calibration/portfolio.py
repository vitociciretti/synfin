"""Portfolio-level calibration: correlation matrix and copula DoF."""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar

from synfin.config import CopulaConfig
from synfin.multivariate.correlation import CorrelationMatrix
from synfin.types import CopulaType


def estimate_correlation(
    returns_panel: np.ndarray,
) -> np.ndarray:
    """Estimate a valid correlation matrix from a returns panel.

    Uses entangle's LedoitWolf estimator if available, otherwise
    falls back to sample correlation with nearest-PSD projection.

    Parameters
    ----------
    returns_panel : ndarray, shape (T, N)
        Panel of asset returns.

    Returns
    -------
    ndarray, shape (N, N)
        Positive semi-definite correlation matrix.
    """
    returns_panel = np.asarray(returns_panel, dtype=np.float64)
    if returns_panel.ndim != 2:
        raise ValueError("returns_panel must be (T, N)")

    # Try entangle for shrinkage estimation
    try:
        from entangle import LedoitWolfEstimator
        est = LedoitWolfEstimator().calibrate().fit(returns_panel.T)
        R = est.get_matrix()
    except ImportError:
        R = np.corrcoef(returns_panel, rowvar=False)

    # Ensure valid correlation matrix
    report = CorrelationMatrix.validate_correlation_matrix(R)
    if not report["positive_semidefinite"] or not report["unit_diagonal"]:
        R = CorrelationMatrix.nearest_psd(R)

    return R


def estimate_copula_dof(
    returns_panel: np.ndarray,
    correlation_matrix: np.ndarray,
    max_pairs: int = 50,
) -> float:
    """Estimate Student-t copula degrees of freedom via pseudo-MLE.

    Uses rank-based probability integral transform and optimizes
    the t-copula log-likelihood over the DoF parameter.

    Parameters
    ----------
    returns_panel : ndarray, shape (T, N)
        Panel of asset returns.
    correlation_matrix : ndarray, shape (N, N)
        Estimated correlation matrix.
    max_pairs : int
        For N > 15, use pairwise DoF estimation with this many random pairs.

    Returns
    -------
    float
        Estimated degrees of freedom.
    """
    returns_panel = np.asarray(returns_panel, dtype=np.float64)
    T, N = returns_panel.shape

    # Rank-based PIT: u_i = rank(x_i) / (T+1)
    U = np.empty_like(returns_panel)
    for j in range(N):
        ranks = stats.rankdata(returns_panel[:, j])
        U[:, j] = ranks / (T + 1)

    if N <= 15:
        return _full_copula_dof(U, correlation_matrix)
    else:
        return _pairwise_copula_dof(U, correlation_matrix, max_pairs)


def _full_copula_dof(
    U: np.ndarray,
    R: np.ndarray,
) -> float:
    """Full N-dimensional t-copula DoF optimization."""
    T, N = U.shape

    def neg_ll(dof: float) -> float:
        # Transform PIT to t quantiles
        X = stats.t.ppf(np.clip(U, 1e-6, 1 - 1e-6), df=dof)

        try:
            L = np.linalg.cholesky(R)
        except np.linalg.LinAlgError:
            R_psd = CorrelationMatrix.nearest_psd(R)
            L = np.linalg.cholesky(R_psd)

        log_det_R = 2.0 * np.sum(np.log(np.diag(L)))

        # t-copula log-likelihood (up to constant)
        ll = 0.0
        for t in range(T):
            x = X[t]
            # Multivariate part
            Linv_x = np.linalg.solve(L, x)
            quad = np.dot(Linv_x, Linv_x)
            ll += (
                -0.5 * log_det_R
                - (dof + N) / 2 * np.log(1 + quad / dof)
                + (dof + 1) / 2 * np.sum(np.log(1 + x * x / dof))
            )

        if not np.isfinite(ll):
            return 1e10
        return -ll

    result = minimize_scalar(neg_ll, bounds=(2.5, 50.0), method="bounded")
    return float(result.x)


def _pairwise_copula_dof(
    U: np.ndarray,
    R: np.ndarray,
    max_pairs: int,
) -> float:
    """Estimate DoF via median of pairwise estimates for large N."""
    T, N = U.shape
    rng = np.random.default_rng(42)

    # Generate random pairs
    all_pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    if len(all_pairs) > max_pairs:
        idx = rng.choice(len(all_pairs), size=max_pairs, replace=False)
        pairs = [all_pairs[k] for k in idx]
    else:
        pairs = all_pairs

    dof_estimates = []
    for i, j in pairs:
        R_pair = np.array([[1.0, R[i, j]], [R[i, j], 1.0]])
        U_pair = U[:, [i, j]]
        try:
            dof = _full_copula_dof(U_pair, R_pair)
            dof_estimates.append(dof)
        except (np.linalg.LinAlgError, ValueError, RuntimeError):
            continue

    if not dof_estimates:
        return 8.0  # sensible default

    return float(np.median(dof_estimates))


def calibrate_portfolio(
    returns_panel: np.ndarray,
) -> tuple[np.ndarray, CopulaConfig]:
    """Estimate correlation matrix and copula parameters.

    Parameters
    ----------
    returns_panel : ndarray, shape (T, N)
        Panel of asset returns.

    Returns
    -------
    tuple[ndarray, CopulaConfig]
        Correlation matrix and fitted copula config.
    """
    R = estimate_correlation(returns_panel)
    dof = estimate_copula_dof(returns_panel, R)

    config = CopulaConfig(
        enabled=True,
        copula_type=CopulaType.STUDENT_T,
        dof=dof,
    )

    return R, config
