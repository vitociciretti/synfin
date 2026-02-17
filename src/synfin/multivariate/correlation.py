"""Correlation matrix analysis, validation, and repair utilities.

Provides Marchenko-Pastur random matrix theory bounds for eigenvalue
classification, Higham (2002) nearest positive-semidefinite projection,
and various matrix health diagnostics.
"""

from __future__ import annotations

import warnings

import numpy as np

from synfin.types import Float1D


class CorrelationMatrix:
    """Static utility class for correlation matrix operations."""

    # -- Marchenko-Pastur bounds --
    @staticmethod
    def marchenko_pastur_bounds(
        N: int, T: int
    ) -> tuple[float, float]:
        """Compute Marchenko-Pastur eigenvalue bounds for a random matrix.

        For a random N x T matrix with i.i.d. entries, the bulk
        eigenvalue density is supported on [lambda_min, lambda_max].

        Parameters
        ----------
        N : int
            Number of variables (assets).
        T : int
            Number of observations (time steps).

        Returns
        -------
        tuple[float, float]
            (lambda_min, lambda_max) bounds.
        """
        q = N / T
        sigma2 = 1.0  # standardised
        lambda_max = sigma2 * (1.0 + np.sqrt(q)) ** 2
        lambda_min = sigma2 * (1.0 - np.sqrt(q)) ** 2
        return float(lambda_min), float(lambda_max)

    # -- Eigenvalue classification --
    @staticmethod
    def classify_eigenvalues(
        eigenvalues: Float1D, N: int, T: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Classify eigenvalues as signal or noise using MP bounds.

        Eigenvalues above the Marchenko-Pastur upper bound are
        classified as signal; those within the bulk are noise.

        Parameters
        ----------
        eigenvalues : Float1D
            Eigenvalues (any order).
        N : int
            Number of variables.
        T : int
            Number of observations.

        Returns
        -------
        tuple[ndarray, ndarray]
            (signal_indices, noise_indices) integer index arrays.
        """
        _, lambda_max = CorrelationMatrix.marchenko_pastur_bounds(N, T)
        signal_idx = np.where(eigenvalues > lambda_max)[0]
        noise_idx = np.where(eigenvalues <= lambda_max)[0]
        return signal_idx, noise_idx

    # -- Nearest PSD (Higham 2002) --
    @staticmethod
    def nearest_psd(
        R: np.ndarray, max_iter: int = 100, tol: float = 1e-10
    ) -> np.ndarray:
        """Find the nearest positive-semidefinite correlation matrix.

        Uses the Higham (2002) alternating projections algorithm, which
        alternates between projecting onto the set of PSD matrices
        (by clamping negative eigenvalues) and projecting onto the set
        of matrices with unit diagonal.

        Parameters
        ----------
        R : ndarray, shape (N, N)
            Input symmetric matrix.
        max_iter : int
            Maximum number of alternating projection iterations.
        tol : float
            Convergence tolerance on the Frobenius norm change.

        Returns
        -------
        ndarray, shape (N, N)
            Nearest PSD correlation matrix.
        """
        N = R.shape[0]
        Y = R.copy()
        delta_S = np.zeros_like(R)

        for _ in range(max_iter):
            # Dykstra correction
            R_diff = Y - delta_S

            # Project onto PSD cone
            eigvals, eigvecs = np.linalg.eigh(R_diff)
            eigvals = np.maximum(eigvals, 0.0)
            X = eigvecs @ np.diag(eigvals) @ eigvecs.T

            # Dykstra correction update
            delta_S = X - R_diff

            # Project onto unit-diagonal matrices
            Y_new = X.copy()
            np.fill_diagonal(Y_new, 1.0)

            # Symmetrise
            Y_new = (Y_new + Y_new.T) / 2.0

            # Convergence check
            diff = np.linalg.norm(Y_new - Y, ord="fro")
            Y = Y_new
            if diff < tol:
                break

        # Final PSD clamp (ensure no negative eigenvalues from rounding)
        eigvals, eigvecs = np.linalg.eigh(Y)
        eigvals = np.maximum(eigvals, 0.0)
        Y = eigvecs @ np.diag(eigvals) @ eigvecs.T
        np.fill_diagonal(Y, 1.0)
        Y = (Y + Y.T) / 2.0

        return Y

    # -- Validation --
    @staticmethod
    def validate_correlation_matrix(R: np.ndarray) -> dict:
        """Run a suite of checks on a correlation matrix.

        Parameters
        ----------
        R : ndarray, shape (N, N)
            Candidate correlation matrix.

        Returns
        -------
        dict
            Keys: 'symmetric', 'unit_diagonal', 'positive_semidefinite',
            'bounded', 'condition_number', 'min_eigenvalue'.
        """
        eigvals = np.linalg.eigvalsh(R)
        diag = np.diag(R)

        return {
            "symmetric": bool(np.allclose(R, R.T, atol=1e-10)),
            "unit_diagonal": bool(np.allclose(diag, 1.0, atol=1e-10)),
            "positive_semidefinite": bool(eigvals.min() >= -1e-10),
            "bounded": bool(
                np.all(R >= -1.0 - 1e-10) and np.all(R <= 1.0 + 1e-10)
            ),
            "condition_number": float(
                eigvals.max() / max(eigvals.min(), 1e-15)
            ),
            "min_eigenvalue": float(eigvals.min()),
        }

    # -- Spectral diagnostics --
    @staticmethod
    def absorption_ratio(eigenvalues: Float1D, k: int) -> float:
        """Absorption ratio: fraction of total variance explained by top-k.

        AR = sum(lambda_1..k) / sum(lambda_1..N)

        Higher values indicate more concentrated risk.

        Parameters
        ----------
        eigenvalues : Float1D
            All eigenvalues (any order).
        k : int
            Number of top eigenvalues to include.

        Returns
        -------
        float
            Absorption ratio in [0, 1].
        """
        sorted_eigs = np.sort(eigenvalues)[::-1]
        total = eigenvalues.sum()
        if total <= 0.0:
            return 0.0
        return float(sorted_eigs[:k].sum() / total)

    @staticmethod
    def participation_ratio(eigenvalues: Float1D) -> float:
        """Participation ratio: effective number of significant eigenvalues.

        PR = (sum lambda_i)^2 / sum(lambda_i^2)

        Equals N for identity matrix, 1 for rank-1 matrix.

        Parameters
        ----------
        eigenvalues : Float1D
            All eigenvalues.

        Returns
        -------
        float
            Effective dimensionality.
        """
        total = eigenvalues.sum()
        sum_sq = (eigenvalues ** 2).sum()
        if sum_sq <= 0.0:
            return 0.0
        return float(total ** 2 / sum_sq)

    @staticmethod
    def condition_number(R: np.ndarray) -> float:
        """Condition number of the correlation matrix.

        kappa = lambda_max / lambda_min

        Parameters
        ----------
        R : ndarray, shape (N, N)

        Returns
        -------
        float
            Condition number (>= 1). inf if singular.
        """
        eigvals = np.linalg.eigvalsh(R)
        lmin = eigvals.min()
        lmax = eigvals.max()
        if lmin <= 0.0:
            return float("inf")
        return float(lmax / lmin)

    @staticmethod
    def sanitize(R: np.ndarray) -> np.ndarray:
        """Validate and repair a correlation matrix if necessary.

        If the matrix is not PSD or lacks unit diagonal, it is projected
        to the nearest valid correlation matrix via Higham's algorithm.

        Parameters
        ----------
        R : ndarray, shape (N, N)
            Candidate correlation matrix.

        Returns
        -------
        ndarray, shape (N, N)
            Valid PSD correlation matrix with unit diagonal.
        """
        report = CorrelationMatrix.validate_correlation_matrix(R)
        if not report["positive_semidefinite"] or not report["unit_diagonal"]:
            warnings.warn(
                "Correlation matrix is not valid PSD with unit diagonal — "
                "projecting to nearest valid correlation matrix.",
                stacklevel=2,
            )
            R = CorrelationMatrix.nearest_psd(R)
        return R
