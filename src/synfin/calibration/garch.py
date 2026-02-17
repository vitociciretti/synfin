"""GJR-GARCH(1,1) quasi-maximum-likelihood calibration with multi-start.

Features:
- Multi-start optimisation (4 diverse starting points)
- Numba-accelerated GARCH filter (with Python fallback)
- Hessian-based parameter standard errors
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from synfin.config import VolatilityConfig
from synfin.types import VolatilityType

# Numba-accelerated single-path GARCH filter (optional)
try:
    from synfin._numerics.garch_kernel import gjr_garch_filter_1d as _numba_filter

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

# ---------------------------------------------------------------------------
# Named constants (avoid magic numbers throughout the module)
# ---------------------------------------------------------------------------
_MIN_VARIANCE: float = 1e-20       # floor for conditional variance
_MIN_INITIAL_VAR: float = 1e-10    # floor for sigma2_0
_STATIONARITY_LIMIT: float = 0.9999  # reject persistence above this
_PENALTY: float = 1e10             # penalty returned for infeasible params
_HESSIAN_EPS: float = 1e-5         # step size for numerical Hessian


@dataclass
class GARCHFitResult:
    """Output of GARCH calibration."""

    config: VolatilityConfig
    standardized_residuals: np.ndarray
    conditional_variance: np.ndarray
    log_likelihood: float
    aic: float
    bic: float
    converged: bool = True
    param_std_errors: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# GARCH filter
# ---------------------------------------------------------------------------

def _garch_filter(
    returns: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run GJR-GARCH(1,1) filter, returning (sigma2, z).

    Uses the Numba-accelerated kernel when available, otherwise
    falls back to a pure-Python loop.
    """
    persistence = alpha + beta + gamma / 2
    if persistence >= 1.0:
        sigma2_0 = float(np.var(returns))
    else:
        sigma2_0 = omega / (1.0 - persistence)
    sigma2_0 = max(sigma2_0, _MIN_INITIAL_VAR)

    if _HAS_NUMBA:
        return _numba_filter(returns, omega, alpha, beta, gamma, sigma2_0)

    # Python fallback
    T = len(returns)
    sigma2 = np.empty(T, dtype=np.float64)
    z = np.empty(T, dtype=np.float64)

    sigma2[0] = sigma2_0
    z[0] = returns[0] / np.sqrt(sigma2_0)

    for t in range(1, T):
        lev = gamma if z[t - 1] < 0.0 else 0.0
        sigma2[t] = (
            omega
            + (alpha + lev) * returns[t - 1] ** 2
            + beta * sigma2[t - 1]
        )
        sigma2[t] = max(sigma2[t], _MIN_VARIANCE)
        z[t] = returns[t] / np.sqrt(sigma2[t])

    return sigma2, z


# ---------------------------------------------------------------------------
# Negative log-likelihood
# ---------------------------------------------------------------------------

def _neg_log_likelihood(
    params: np.ndarray,
    returns: np.ndarray,
) -> float:
    """Negative Gaussian QML log-likelihood for GJR-GARCH(1,1)."""
    omega, alpha, beta, gamma = params

    # Stationarity penalty
    persistence = alpha + beta + gamma / 2
    if persistence >= _STATIONARITY_LIMIT or omega <= 0:
        return _PENALTY

    sigma2, z = _garch_filter(returns, omega, alpha, beta, gamma)

    # LL = -0.5 * sum(log(sigma2_t) + z_t^2)  (ignoring constant)
    ll = -0.5 * np.sum(np.log(sigma2) + z * z)

    if not np.isfinite(ll):
        return _PENALTY
    return -ll


# ---------------------------------------------------------------------------
# Hessian-based standard errors
# ---------------------------------------------------------------------------

def _numerical_hessian(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    eps: float = _HESSIAN_EPS,
) -> np.ndarray:
    """Compute the Hessian of *f* at *x* via central finite differences.

    Uses the 4-point stencil: H_ij ≈ (f(x+ei+ej) - f(x+ei-ej)
    - f(x-ei+ej) + f(x-ei-ej)) / (4*eps^2).
    """
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei = np.zeros(n)
            ej = np.zeros(n)
            ei[i] = eps
            ej[j] = eps
            H[i, j] = (
                f(x + ei + ej)
                - f(x + ei - ej)
                - f(x - ei + ej)
                + f(x - ei - ej)
            ) / (4 * eps * eps)
            H[j, i] = H[i, j]
    return H


def _compute_param_std_errors(
    returns: np.ndarray,
    params: np.ndarray,
) -> dict[str, float]:
    """Estimate parameter standard errors from the observed information matrix.

    The Hessian of the negative log-likelihood at the optimum is the
    observed Fisher information.  Its inverse gives the asymptotic
    variance-covariance matrix of the MLE.
    """
    names = ("omega", "alpha", "beta", "gamma")
    try:
        H = _numerical_hessian(
            lambda x: _neg_log_likelihood(x, returns), params
        )
        cov = np.linalg.inv(H)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        return {name: float(s) for name, s in zip(names, se)}
    except (np.linalg.LinAlgError, ValueError):
        return {name: float("nan") for name in names}


# ---------------------------------------------------------------------------
# Starting points
# ---------------------------------------------------------------------------

def _make_starting_points(sample_var: float) -> list[np.ndarray]:
    """Generate diverse starting points for multi-start optimization.

    Returns 4 starting points covering different GARCH regimes:
    high-persistence, moderate, low-persistence, and leverage-heavy.
    """
    return [
        # High persistence (typical equity)
        np.array([sample_var * 0.05, 0.05, 0.90, 0.03]),
        # Moderate persistence
        np.array([sample_var * 0.10, 0.08, 0.85, 0.05]),
        # Low persistence / high alpha
        np.array([sample_var * 0.20, 0.15, 0.70, 0.08]),
        # Strong leverage effect
        np.array([sample_var * 0.03, 0.03, 0.92, 0.10]),
    ]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def calibrate_garch(
    returns: np.ndarray,
    initial_params: tuple[float, ...] | None = None,
) -> GARCHFitResult:
    """Fit GJR-GARCH(1,1) to a return series via quasi-MLE.

    Uses multi-start optimization with 4 diverse starting points
    and selects the fit with the highest log-likelihood.  Hessian-based
    parameter standard errors are computed at the optimum.

    Parameters
    ----------
    returns : ndarray, shape (T,)
        Log-return series.
    initial_params : tuple, optional
        Starting (omega, alpha, beta, gamma). If provided, only this
        single starting point is used. If None, multi-start is applied.

    Returns
    -------
    GARCHFitResult
    """
    returns = np.asarray(returns, dtype=np.float64).ravel()
    T = len(returns)
    sample_var = float(np.var(returns))

    bounds = [
        (1e-10, sample_var * 10),  # omega
        (0.0, 0.5),               # alpha
        (0.0, 0.999),             # beta
        (0.0, 0.5),               # gamma
    ]

    if initial_params is not None:
        starting_points = [np.array(initial_params)]
    else:
        starting_points = _make_starting_points(sample_var)

    best_result = None
    best_nll = np.inf
    any_converged = False

    for x0 in starting_points:
        # Clip starting point to bounds
        x0_clipped = np.clip(
            x0,
            [b[0] for b in bounds],
            [b[1] for b in bounds],
        )

        try:
            result = minimize(
                _neg_log_likelihood,
                x0_clipped,
                args=(returns,),
                method="L-BFGS-B",
                bounds=bounds,
            )
        except (ValueError, np.linalg.LinAlgError):
            continue

        if result.success:
            any_converged = True

        if result.fun < best_nll:
            best_nll = result.fun
            best_result = result

    if best_result is None:
        # Fallback: return sample-variance constant-vol model
        warnings.warn(
            "GARCH calibration: all starting points failed. "
            "Returning constant-volatility fallback.",
            stacklevel=2,
        )
        sigma2 = np.full(T, sample_var)
        z = returns / np.sqrt(sample_var)
        config = VolatilityConfig(
            enabled=True,
            model=VolatilityType.GJR_GARCH,
            omega=sample_var * 0.05,
            alpha=0.05,
            beta=0.90,
            gamma=0.0,
        )
        return GARCHFitResult(
            config=config,
            standardized_residuals=z,
            conditional_variance=sigma2,
            log_likelihood=-0.5 * T * (np.log(sample_var) + 1.0),
            aic=np.inf,
            bic=np.inf,
            converged=False,
        )

    if not any_converged:
        warnings.warn(
            "GARCH calibration: optimizer did not fully converge. "
            "Results may be approximate.",
            stacklevel=2,
        )

    omega, alpha, beta, gamma = best_result.x
    sigma2, z = _garch_filter(returns, omega, alpha, beta, gamma)
    ll = -best_result.fun

    n_params = 4
    aic = -2 * ll + 2 * n_params
    bic = -2 * ll + n_params * np.log(T)

    # Hessian-based standard errors
    param_se = _compute_param_std_errors(returns, best_result.x)

    config = VolatilityConfig(
        enabled=True,
        model=VolatilityType.GJR_GARCH,
        omega=float(omega),
        alpha=float(alpha),
        beta=float(beta),
        gamma=float(gamma),
    )

    return GARCHFitResult(
        config=config,
        standardized_residuals=z,
        conditional_variance=sigma2,
        log_likelihood=ll,
        aic=aic,
        bic=bic,
        converged=any_converged,
        param_std_errors=param_se,
    )
