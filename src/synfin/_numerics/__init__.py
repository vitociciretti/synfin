"""Numba-accelerated numerical kernels (internal).

Exports small helper functions used by the validation layer.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def hill_estimator(sorted_abs: np.ndarray, k: int) -> float:
    """Hill estimator for the tail index.

    Parameters
    ----------
    sorted_abs : ndarray
        Absolute returns sorted **descending** (largest first).
    k : int
        Number of upper-order statistics to use.

    Returns
    -------
    float
        Estimated tail index alpha (higher = thinner tails).
    """
    threshold = sorted_abs[k]
    if threshold <= 0.0:
        return 0.0
    log_sum = 0.0
    for i in range(k):
        if sorted_abs[i] > 0.0:
            log_sum += np.log(sorted_abs[i] / threshold)
    if log_sum <= 0.0:
        return 0.0
    return float(k) / log_sum


@njit(cache=True)
def acf_numba(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Direct autocorrelation function (avoids FFT overhead for small lags).

    Parameters
    ----------
    x : ndarray, shape (T,)
    max_lag : int

    Returns
    -------
    ndarray, shape (max_lag + 1,)
        ACF values at lags 0, 1, ..., max_lag.
    """
    n = x.shape[0]
    mean = 0.0
    for i in range(n):
        mean += x[i]
    mean /= n

    var = 0.0
    for i in range(n):
        d = x[i] - mean
        var += d * d
    var /= n

    if var < 1e-30:
        return np.zeros(max_lag + 1, dtype=np.float64)

    result = np.empty(max_lag + 1, dtype=np.float64)
    result[0] = 1.0
    for lag in range(1, max_lag + 1):
        cov = 0.0
        for i in range(n - lag):
            cov += (x[i] - mean) * (x[i + lag] - mean)
        cov /= n
        result[lag] = cov / var

    return result
