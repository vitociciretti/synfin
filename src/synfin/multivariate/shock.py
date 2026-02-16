"""Eigenvalue-based correlation shock.

Applies a multiplicative shock to targeted eigenvalues of the
correlation matrix (signal or all), then redistributes the residual
to maintain trace = N, reconstructs the matrix, and renormalises
the diagonal to unity.
"""

from __future__ import annotations

import numpy as np

from synfin.config import CorrelationShockConfig
from synfin.multivariate.correlation import CorrelationMatrix


class CorrelationShock:
    """Apply eigenvalue-based shocks to a correlation matrix.

    Algorithm
    ---------
    1. Eigendecompose R = V diag(lambda) V^T
    2. Classify eigenvalues via Marchenko-Pastur into signal / noise
    3. Shock targeted eigenvalues: lambda'_i = lambda_i * (1 + s)
    4. Redistribute deficit/surplus across non-targeted eigenvalues
       to maintain trace = N
    5. Reconstruct R' = V diag(lambda') V^T
    6. Renormalise diagonal to 1
    7. Validate PSD; if not, project to nearest PSD
    """

    def __init__(self, config: CorrelationShockConfig) -> None:
        self._config = config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def apply(self, R: np.ndarray, t_samples: int | None = None) -> np.ndarray:
        """Apply the correlation shock to the matrix R.

        Parameters
        ----------
        R : ndarray, shape (N, N)
            Input correlation matrix (must be symmetric, PSD, unit diagonal).
        t_samples : int, optional
            Number of time samples used to estimate the correlation matrix.
            Required for accurate Marchenko-Pastur eigenvalue classification.
            If not provided, falls back to ``max(N * 10, 252)``.

        Returns
        -------
        ndarray, shape (N, N)
            Shocked correlation matrix.
        """
        if not self._config.enabled:
            return R.copy()

        N = R.shape[0]
        s = self._config.shock_magnitude

        # 1. Eigendecompose (ascending order from eigh)
        eigenvalues, eigenvectors = np.linalg.eigh(R)

        # 2. Classify via Marchenko-Pastur
        T_est = t_samples if t_samples is not None else max(N * 10, 252)
        signal_idx, noise_idx = CorrelationMatrix.classify_eigenvalues(
            eigenvalues, N, T_est
        )

        # 3. Determine which eigenvalues to shock
        target = self._config.target_eigenvalues
        if target == "signal":
            target_idx = signal_idx
        elif target == "all":
            target_idx = np.arange(N)
        else:
            # Explicit tuple of indices
            target_idx = np.array(target, dtype=np.intp)

        # If no eigenvalues classified as signal, shock the largest one
        if len(target_idx) == 0:
            target_idx = np.array([N - 1])

        non_target_idx = np.setdiff1d(np.arange(N), target_idx)

        # 4. Shock targeted eigenvalues
        shocked = eigenvalues.copy()
        shocked[target_idx] *= (1.0 + s)

        # 5. Redistribute to maintain trace = N
        original_trace = float(N)  # trace of correlation matrix is always N
        shocked_target_sum = shocked[target_idx].sum()

        if len(non_target_idx) > 0:
            remaining_budget = original_trace - shocked_target_sum
            current_non_target_sum = eigenvalues[non_target_idx].sum()

            if current_non_target_sum > 0:
                scale = remaining_budget / current_non_target_sum
                shocked[non_target_idx] = eigenvalues[non_target_idx] * scale
            else:
                # Distribute equally
                shocked[non_target_idx] = remaining_budget / len(non_target_idx)

        # Ensure no negative eigenvalues
        shocked = np.maximum(shocked, 1e-10)

        # Re-scale to ensure exact trace = N
        shocked *= original_trace / shocked.sum()

        # 6. Reconstruct
        R_shocked = eigenvectors @ np.diag(shocked) @ eigenvectors.T

        # 7. Renormalise diagonal to 1
        d = np.sqrt(np.diag(R_shocked))
        d[d < 1e-15] = 1.0
        D_inv = np.diag(1.0 / d)
        R_shocked = D_inv @ R_shocked @ D_inv

        # Symmetrise
        R_shocked = (R_shocked + R_shocked.T) / 2.0

        # 8. Validate PSD; project if needed
        min_eig = np.linalg.eigvalsh(R_shocked).min()
        if min_eig < -1e-10:
            R_shocked = CorrelationMatrix.nearest_psd(R_shocked)

        return R_shocked
