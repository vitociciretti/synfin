"""Regime-switching model calibration via Hamilton (1989) filter + EM.

Estimates a K-regime Gaussian model with constant volatility per regime
and a Markov transition matrix.  Regime 0 is always the lowest-volatility
(calm) state; regime K-1 is the highest-volatility (stressed) state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from synfin.config import RegimeConfig, VolatilityConfig

_TINY: float = 1e-300  # numerical floor for log / division


@dataclass
class RegimeFitResult:
    """Output of regime calibration."""

    config: RegimeConfig
    smoothed_probabilities: np.ndarray   # (T, K)
    regime_means: np.ndarray             # (K,)
    regime_volatilities: np.ndarray      # (K,)
    log_likelihood: float
    n_iterations: int
    converged: bool


def _stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Compute the stationary distribution of a transition matrix."""
    eigvals, eigvecs = np.linalg.eig(P.T)
    idx = np.argmin(np.abs(eigvals - 1.0))
    pi = np.abs(eigvecs[:, idx].real)
    return pi / pi.sum()


def calibrate_regime(
    returns: np.ndarray,
    n_regimes: int = 2,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> RegimeFitResult:
    """Fit a K-regime Gaussian switching model via Hamilton filter + EM.

    Parameters
    ----------
    returns : ndarray, shape (T,)
        Log-return series.
    n_regimes : int
        Number of hidden Markov states (default 2).
    max_iter : int
        Maximum EM iterations.
    tol : float
        Convergence tolerance on log-likelihood change.

    Returns
    -------
    RegimeFitResult
    """
    returns = np.asarray(returns, dtype=np.float64).ravel()
    T = len(returns)
    K = n_regimes

    # ------------------------------------------------------------------
    # Initialise: split by absolute-return quantiles
    # ------------------------------------------------------------------
    abs_r = np.abs(returns)
    thresholds = np.percentile(abs_r, np.linspace(0, 100, K + 1)[1:-1])

    mu = np.zeros(K)
    sigma = np.zeros(K)
    for k in range(K):
        if k == 0:
            mask = abs_r <= thresholds[0] if K > 1 else np.ones(T, dtype=bool)
        elif k == K - 1:
            mask = abs_r > thresholds[-1]
        else:
            mask = (abs_r > thresholds[k - 1]) & (abs_r <= thresholds[k])
        if mask.sum() > 1:
            mu[k] = float(returns[mask].mean())
            sigma[k] = max(float(returns[mask].std()), 1e-8)
        else:
            mu[k] = 0.0
            sigma[k] = float(abs_r.std()) * (k + 1) / K

    # Sort so regime 0 = lowest volatility
    order = np.argsort(sigma)
    mu, sigma = mu[order], sigma[order]

    # Persistent initial transition matrix
    P = np.full((K, K), 0.02 / max(K - 1, 1))
    np.fill_diagonal(P, 0.98)

    pi = np.ones(K) / K
    prev_ll = -np.inf
    converged = False
    n_iter = 0

    # ------------------------------------------------------------------
    # EM loop
    # ------------------------------------------------------------------
    for iteration in range(max_iter):
        n_iter = iteration + 1

        # --- E-step: Hamilton forward filter ----
        filtered = np.zeros((T, K))
        predicted = np.zeros((T, K))
        eta = np.zeros((T, K))          # regime-conditional densities
        log_lik = 0.0

        for t in range(T):
            predicted[t] = pi if t == 0 else filtered[t - 1] @ P

            for k in range(K):
                eta[t, k] = stats.norm.pdf(returns[t], mu[k], sigma[k])

            joint = predicted[t] * eta[t]
            f_t = joint.sum()
            if f_t > _TINY:
                filtered[t] = joint / f_t
                log_lik += np.log(f_t)
            else:
                filtered[t] = predicted[t]

        # --- E-step: Kim backward smoother ---
        smoothed = np.zeros((T, K))
        smoothed[-1] = filtered[-1]

        # Joint P(S_t=j, S_{t+1}=k | Y_{1:T})
        xi = np.zeros((T - 1, K, K))

        for t in range(T - 2, -1, -1):
            for j in range(K):
                for k in range(K):
                    denom = predicted[t + 1, k]
                    if denom > _TINY:
                        xi[t, j, k] = (
                            filtered[t, j] * P[j, k]
                            * smoothed[t + 1, k] / denom
                        )
            smoothed[t] = xi[t].sum(axis=1)
            s = smoothed[t].sum()
            if s > 0:
                smoothed[t] /= s

        # --- Check convergence ---
        if abs(log_lik - prev_ll) < tol:
            converged = True
            break
        prev_ll = log_lik

        # --- M-step ---
        # Transition matrix
        new_P = np.zeros((K, K))
        for j in range(K):
            denom = smoothed[:-1, j].sum()
            if denom > _TINY:
                for k in range(K):
                    new_P[j, k] = xi[:, j, k].sum() / denom
        for j in range(K):
            row_sum = new_P[j].sum()
            if row_sum > 0:
                new_P[j] /= row_sum
            else:
                new_P[j] = 1.0 / K
        P = new_P

        # Per-regime means and volatilities
        for k in range(K):
            w_k = smoothed[:, k]
            total_w = w_k.sum()
            if total_w > _TINY:
                mu[k] = float((w_k * returns).sum() / total_w)
                var_k = (w_k * (returns - mu[k]) ** 2).sum() / total_w
                sigma[k] = max(float(np.sqrt(var_k)), 1e-8)

        # Update stationary distribution
        try:
            pi = _stationary_distribution(P)
        except np.linalg.LinAlgError:
            pass

    # ------------------------------------------------------------------
    # Build output — sort by volatility
    # ------------------------------------------------------------------
    order = np.argsort(sigma)
    sigma = sigma[order]
    mu = mu[order]
    P = P[np.ix_(order, order)]
    smoothed = smoothed[:, order]

    regime_vols = tuple(
        VolatilityConfig(enabled=False, sigma_constant=float(sigma[k]))
        for k in range(K)
    )

    config = RegimeConfig(
        enabled=True,
        n_regimes=K,
        transition_matrix=P,
        regime_volatility=regime_vols,
    )

    return RegimeFitResult(
        config=config,
        smoothed_probabilities=smoothed,
        regime_means=mu,
        regime_volatilities=sigma,
        log_likelihood=prev_ll if converged else log_lik,
        n_iterations=n_iter,
        converged=converged,
    )
