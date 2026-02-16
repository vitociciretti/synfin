"""Numba-accelerated copula sampling kernels.

Includes Beasley-Springer-Moro approximation for the normal quantile
function and Abramowitz-Stegun approximation for the normal CDF,
allowing Numba-compiled code to avoid SciPy calls.
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit, prange


# ── Normal quantile (inverse CDF) ────────────────────────────────────────
@njit(cache=True)
def _ndtri(p: float) -> float:
    """Beasley-Springer-Moro rational approximation to Phi^{-1}(p).

    Accurate to ~1e-9 for p in (1e-15, 1-1e-15).
    """
    a = (
        -3.969683028665376e1,
         2.209460984245205e2,
        -2.759285104469687e2,
         1.383577518672690e2,
        -3.066479806614716e1,
         2.506628277459239e0,
    )
    b = (
        -5.447609879822406e1,
         1.615858368580409e2,
        -1.556989798598866e2,
         6.680131188771972e1,
        -1.328068155288572e1,
    )
    c = (
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838e0,
        -2.549732539343734e0,
         4.374664141464968e0,
         2.938163982698783e0,
    )
    d = (
         7.784695709041462e-3,
         3.224671290700398e-1,
         2.445134137142996e0,
         3.754408661907416e0,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )


# ── Normal CDF ────────────────────────────────────────────────────────────
@njit(cache=True)
def _ndtr(x: float) -> float:
    """Abramowitz & Stegun 26.2.17 approximation to Phi(x).

    Accurate to ~7.5e-8.
    """
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    pp = 0.3275911

    sign = 1.0
    if x < 0.0:
        sign = -1.0
    x = abs(x) / math.sqrt(2.0)

    t = 1.0 / (1.0 + pp * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * math.exp(-x * x)

    return 0.5 * (1.0 + sign * y)


# ── Gaussian copula ──────────────────────────────────────────────────────
@njit(cache=True, parallel=True)
def gaussian_copula_sample(
    L: np.ndarray,
    uniforms: np.ndarray,
) -> np.ndarray:
    """Generate correlated uniform samples via Gaussian copula.

    Algorithm
    ---------
    1. z = Phi^{-1}(u)        — transform to standard normal
    2. y = L @ z               — correlate via Cholesky
    3. u_corr = Phi(y)         — back to uniform

    Parameters
    ----------
    L : ndarray, shape (N, N)
        Lower Cholesky factor of the correlation matrix.
    uniforms : ndarray, shape (N, n_samples)
        Independent U(0, 1) draws.

    Returns
    -------
    ndarray, shape (N, n_samples)
        Correlated uniform samples.
    """
    N = uniforms.shape[0]
    n_samples = uniforms.shape[1]

    # Step 1: uniforms -> normals
    z = np.empty((N, n_samples), dtype=np.float64)
    for i in range(N):
        for j in range(n_samples):
            z[i, j] = _ndtri(uniforms[i, j])

    # Step 2: correlate via L @ z
    y = np.empty((N, n_samples), dtype=np.float64)
    for j in prange(n_samples):
        for i in range(N):
            s = 0.0
            for k in range(i + 1):
                s += L[i, k] * z[k, j]
            y[i, j] = s

    # Step 3: normals -> uniforms
    result = np.empty((N, n_samples), dtype=np.float64)
    for i in range(N):
        for j in range(n_samples):
            result[i, j] = _ndtr(y[i, j])

    return result
