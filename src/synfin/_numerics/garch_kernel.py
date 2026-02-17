"""Numba-accelerated GJR-GARCH(1,1) variance recursion.

Time complexity  : O(T) sequential per path, O(T * M) total.
Space complexity : O(T * M) for the output variance array.
Path parallelism via ``prange``.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def gjr_garch_loop(
    z: np.ndarray,
    sigma2: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float,
    sigma2_0: float,
) -> None:
    """GJR-GARCH(1,1) variance recursion (in-place).

    Parameters
    ----------
    z : ndarray, shape (T, M)
        Standardised innovations (zero mean, unit variance).
    sigma2 : ndarray, shape (T, M)
        **Output** — conditional variance (pre-allocated by caller).
    omega, alpha, beta, gamma : float
        GARCH parameters.
    sigma2_0 : float
        Initial conditional variance.
    """
    T = z.shape[0]
    M = z.shape[1]
    for p in prange(M):
        sigma2[0, p] = sigma2_0
        for t in range(1, T):
            z_prev = z[t - 1, p]
            s2_prev = sigma2[t - 1, p]
            lev = gamma if z_prev < 0.0 else 0.0
            sigma2[t, p] = (
                omega
                + (alpha + lev) * s2_prev * z_prev * z_prev
                + beta * s2_prev
            )
            if sigma2[t, p] < 1e-20:
                sigma2[t, p] = 1e-20


@njit(cache=True, parallel=True)
def gjr_garch_regime_loop(
    z: np.ndarray,
    sigma2: np.ndarray,
    regimes: np.ndarray,
    omegas: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    gammas: np.ndarray,
    sigma2_0: float,
) -> None:
    """GJR-GARCH with regime-dependent parameters (in-place).

    Parameters
    ----------
    z : ndarray, shape (T, M)
    sigma2 : ndarray, shape (T, M) — output
    regimes : ndarray of int64, shape (T, M)
    omegas, alphas, betas, gammas : ndarray, shape (K,)
        Per-regime GARCH parameters.
    sigma2_0 : float
    """
    T = z.shape[0]
    M = z.shape[1]
    for p in prange(M):
        sigma2[0, p] = sigma2_0
        for t in range(1, T):
            s = regimes[t, p]
            z_prev = z[t - 1, p]
            s2_prev = sigma2[t - 1, p]
            lev = gammas[s] if z_prev < 0.0 else 0.0
            sigma2[t, p] = (
                omegas[s]
                + (alphas[s] + lev) * s2_prev * z_prev * z_prev
                + betas[s] * s2_prev
            )
            if sigma2[t, p] < 1e-20:
                sigma2[t, p] = 1e-20


@njit(cache=True, parallel=True)
def gjr_garch_transition_loop(
    z: np.ndarray,
    sigma2: np.ndarray,
    regimes: np.ndarray,
    transition_weights: np.ndarray,
    omegas: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    gammas: np.ndarray,
    sigma2_0: float,
) -> None:
    """GJR-GARCH with gradual regime transitions (in-place).

    During a transition, GARCH parameters are linearly interpolated
    between the previous regime and the new regime using transition_weights.

    Parameters
    ----------
    z : ndarray, shape (T, M)
    sigma2 : ndarray, shape (T, M) — output
    regimes : ndarray of int64, shape (T, M)
        Discrete regime states (target regime during transitions).
    transition_weights : ndarray of float64, shape (T, M)
        Weight for the new regime: 1.0 = fully in new regime,
        0.0 = fully in old regime (start of transition).
    omegas, alphas, betas, gammas : ndarray, shape (K,)
        Per-regime GARCH parameters.
    sigma2_0 : float
    """
    T = z.shape[0]
    M = z.shape[1]
    for p in prange(M):
        sigma2[0, p] = sigma2_0
        prev_regime = regimes[0, p]
        for t in range(1, T):
            s_new = regimes[t, p]
            w = transition_weights[t, p]
            z_prev = z[t - 1, p]
            s2_prev = sigma2[t - 1, p]

            if w >= 1.0 or s_new == prev_regime:
                # Fully in new regime (or no switch)
                lev = gammas[s_new] if z_prev < 0.0 else 0.0
                sigma2[t, p] = (
                    omegas[s_new]
                    + (alphas[s_new] + lev) * s2_prev * z_prev * z_prev
                    + betas[s_new] * s2_prev
                )
                prev_regime = s_new
            else:
                # In transition: interpolate between old and new params
                s_old = prev_regime
                lev_old = gammas[s_old] if z_prev < 0.0 else 0.0
                lev_new = gammas[s_new] if z_prev < 0.0 else 0.0

                omega_t = (1.0 - w) * omegas[s_old] + w * omegas[s_new]
                alpha_t = (1.0 - w) * (alphas[s_old] + lev_old) + w * (alphas[s_new] + lev_new)
                beta_t = (1.0 - w) * betas[s_old] + w * betas[s_new]

                sigma2[t, p] = (
                    omega_t
                    + alpha_t * s2_prev * z_prev * z_prev
                    + beta_t * s2_prev
                )

            if sigma2[t, p] < 1e-20:
                sigma2[t, p] = 1e-20


@njit(cache=True)
def gjr_garch_filter_1d(
    returns: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float,
    sigma2_0: float,
) -> tuple:
    """Single-path GJR-GARCH(1,1) filter for calibration.

    Unlike ``gjr_garch_loop`` (which takes standardised innovations), this
    filter operates on **observed returns** and infers the conditional
    variance — the standard calibration formulation.

    Parameters
    ----------
    returns : ndarray, shape (T,)
        Observed log-return series.
    omega, alpha, beta, gamma : float
        GARCH parameters.
    sigma2_0 : float
        Initial conditional variance.

    Returns
    -------
    sigma2 : ndarray, shape (T,)
    z : ndarray, shape (T,)
        Standardised residuals ``returns / sqrt(sigma2)``.
    """
    T = returns.shape[0]
    sigma2 = np.empty(T, dtype=np.float64)
    z = np.empty(T, dtype=np.float64)

    sigma2[0] = sigma2_0
    z[0] = returns[0] / np.sqrt(sigma2_0)

    for t in range(1, T):
        z_prev = z[t - 1]
        lev = gamma if z_prev < 0.0 else 0.0
        sigma2[t] = (
            omega
            + (alpha + lev) * returns[t - 1] * returns[t - 1]
            + beta * sigma2[t - 1]
        )
        if sigma2[t] < 1e-20:
            sigma2[t] = 1e-20
        z[t] = returns[t] / np.sqrt(sigma2[t])

    return sigma2, z
