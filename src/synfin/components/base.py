"""Protocol contracts for all simulation components.

Components are structural-subtyped via ``Protocol`` — any class that
implements the required methods satisfies the contract without explicit
inheritance.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from synfin.types import Float1D, Float2D


# ── Innovation component ─────────────────────────────────────────────────
@runtime_checkable
class InnovationComponent(Protocol):
    """Generates i.i.d. draws from the innovation distribution."""

    @property
    def enabled(self) -> bool: ...

    def sample(
        self, n_steps: int, n_paths: int, rng: np.random.Generator
    ) -> Float2D:
        """Draw ``(n_steps, n_paths)`` standardised innovations."""
        ...

    def log_pdf(self, x: Float1D) -> Float1D:
        """Log probability density (used by diagnostics)."""
        ...

    def ppf(self, u: Float2D) -> Float2D:
        """Percent-point function (inverse CDF) for copula transform."""
        ...


# ── Volatility component ─────────────────────────────────────────────────
@runtime_checkable
class VolatilityComponent(Protocol):
    """Produces conditional standard-deviation paths."""

    @property
    def enabled(self) -> bool: ...

    def simulate(self, innovations: Float2D, sigma0: float) -> Float2D:
        """Compute sigma_t given standardised innovations.

        Parameters
        ----------
        innovations : Float2D
            ``(n_steps, n_paths)`` standardised innovations.
        sigma0 : float
            Initial volatility.

        Returns
        -------
        Float2D
            ``(n_steps, n_paths)`` conditional standard deviations.
        """
        ...


# ── Mean component ────────────────────────────────────────────────────────
@runtime_checkable
class MeanComponent(Protocol):
    """Conditional mean model."""

    @property
    def enabled(self) -> bool: ...

    def conditional_mean_at(
        self, past_returns: Float2D, t: int
    ) -> Float1D:
        """Return conditional mean at time *t*.

        Parameters
        ----------
        past_returns : Float2D
            Full return array so far, ``(T, n_paths)``.
        t : int
            Current time index.

        Returns
        -------
        Float1D
            ``(n_paths,)`` conditional mean.
        """
        ...


# ── Jump component ────────────────────────────────────────────────────────
@runtime_checkable
class JumpComponent(Protocol):
    """Jump-process component."""

    @property
    def enabled(self) -> bool: ...

    def simulate(
        self, n_steps: int, n_paths: int, rng: np.random.Generator
    ) -> Float2D:
        """Generate jump returns, ``(n_steps, n_paths)``."""
        ...


# ── Regime component ──────────────────────────────────────────────────────
@runtime_checkable
class RegimeComponent(Protocol):
    """Regime-switching state machine."""

    @property
    def enabled(self) -> bool: ...

    @property
    def n_regimes(self) -> int: ...

    def simulate_states(
        self, n_steps: int, n_paths: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate integer regime states and transition weights.

        Returns
        -------
        states : ndarray of int64, shape ``(n_steps, n_paths)``
        transition_weights : ndarray of float64, shape ``(n_steps, n_paths)``
        """
        ...
