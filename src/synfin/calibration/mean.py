"""AR(p) mean calibration via OLS with BIC order selection."""

from __future__ import annotations

import numpy as np

from synfin.config import MeanConfig


def calibrate_mean(
    returns: np.ndarray,
    max_p: int = 5,
) -> MeanConfig:
    """Fit AR(p) model to *returns* and select order via BIC.

    Parameters
    ----------
    returns : ndarray, shape (T,)
        Log-return series.
    max_p : int
        Maximum autoregressive order to consider.

    Returns
    -------
    MeanConfig
        Fitted mean configuration.
    """
    returns = np.asarray(returns, dtype=np.float64).ravel()
    T = len(returns)

    best_bic = np.inf
    best_p = 0
    best_c = float(np.mean(returns))
    best_phi: tuple[float, ...] = ()

    for p in range(0, max_p + 1):
        if T - p < p + 2:
            break

        # Build design matrix: [1, r_{t-1}, ..., r_{t-p}]
        y = returns[p:]
        n = len(y)
        X = np.ones((n, p + 1), dtype=np.float64)
        for lag in range(1, p + 1):
            X[:, lag] = returns[p - lag : T - lag]

        # OLS via least-squares
        coeffs, residuals, _, _ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coeffs
        sigma2 = float(np.var(resid, ddof=p + 1)) if n > p + 1 else float(np.var(resid))
        if sigma2 <= 0:
            sigma2 = 1e-20

        # BIC = n * log(sigma2) + (p+1) * log(n)
        bic = n * np.log(sigma2) + (p + 1) * np.log(n)

        if bic < best_bic:
            best_bic = bic
            best_p = p
            best_c = float(coeffs[0])
            best_phi = tuple(float(c) for c in coeffs[1:])

    if best_p == 0:
        return MeanConfig(enabled=False, c=best_c, phi=())

    return MeanConfig(enabled=True, c=best_c, phi=best_phi)
