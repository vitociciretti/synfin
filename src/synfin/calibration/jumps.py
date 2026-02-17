"""Threshold-based jump detection and parameter estimation."""

from __future__ import annotations

import numpy as np

from synfin.config import JumpConfig
from synfin.types import JumpType


def calibrate_jumps(
    standardized_residuals: np.ndarray,
    conditional_vol: np.ndarray,
    threshold: float = 3.0,
    min_jumps: int = 3,
) -> JumpConfig:
    """Detect jumps and estimate Poisson-Gaussian parameters.

    A jump is flagged when |z_t| exceeds *threshold* standard deviations.

    Parameters
    ----------
    standardized_residuals : ndarray, shape (T,)
        GARCH-filtered standardized residuals.
    conditional_vol : ndarray, shape (T,)
        Conditional volatility (sqrt of conditional variance).
    threshold : float
        Number of standard deviations for jump detection.
    min_jumps : int
        Minimum detected jumps required to enable the jump component.

    Returns
    -------
    JumpConfig
    """
    z = np.asarray(standardized_residuals, dtype=np.float64).ravel()
    sigma = np.asarray(conditional_vol, dtype=np.float64).ravel()
    T = len(z)

    jump_mask = np.abs(z) > threshold
    n_jumps = int(np.sum(jump_mask))

    if n_jumps < min_jumps:
        return JumpConfig(enabled=False)

    # Estimate parameters in return scale using per-observation volatility
    jump_sizes = z[jump_mask] * sigma[jump_mask]

    lambda_j = n_jumps / T
    mu_j = float(np.mean(jump_sizes))
    sigma_j = float(np.std(jump_sizes, ddof=1)) if n_jumps > 1 else float(np.mean(sigma)) * 0.01

    return JumpConfig(
        enabled=True,
        jump_type=JumpType.POISSON_GAUSSIAN,
        lambda_j=lambda_j,
        mu_j=mu_j,
        sigma_j=max(sigma_j, 1e-8),
    )
