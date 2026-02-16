"""Shared utility functions."""

from __future__ import annotations

import numpy as np

from synfin.types import Float1D, Float2D


def annualize_vol(daily_vol: float, periods_per_year: int = 252) -> float:
    """Convert daily volatility to annualized."""
    return daily_vol * np.sqrt(periods_per_year)


def returns_to_prices(
    returns: Float2D, initial_price: float = 100.0
) -> Float2D:
    """Convert log returns to price levels."""
    return initial_price * np.exp(np.cumsum(returns, axis=0))


def rolling_window(arr: Float1D, window: int) -> Float2D:
    """Create a rolling window view of a 1-D array.

    Returns shape ``(len(arr) - window + 1, window)``.
    """
    n = arr.shape[0]
    if n < window:
        raise ValueError(f"Array length {n} < window {window}")
    shape = (n - window + 1, window)
    strides = (arr.strides[0], arr.strides[0])
    return np.lib.stride_tricks.as_strided(arr, shape=shape, strides=strides)


def ensure_psd(R: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Clip negative eigenvalues to *tol* to ensure PSD."""
    eigvals, Q = np.linalg.eigh(R)
    eigvals = np.maximum(eigvals, tol)
    return Q @ np.diag(eigvals) @ Q.T


def seed_to_rng(seed: int | None) -> np.random.Generator:
    """Create a ``Generator`` from *seed*, handling ``None``."""
    return np.random.default_rng(seed)
