"""Markov regime-switching model.

S_t follows a discrete-state Markov chain with K states and a K x K
transition matrix P.  Each state indexes a set of regime-specific
parameters (volatility, mean, innovation configs).
"""

from __future__ import annotations

import numpy as np

from synfin.config import RegimeConfig


class SingleRegime:
    """Dummy single-regime (always state 0).  Used when regimes disabled."""

    def __init__(self, config: RegimeConfig) -> None:
        self._config = config

    @property
    def enabled(self) -> bool:
        return False

    @property
    def n_regimes(self) -> int:
        return 1

    def simulate_states(
        self, n_steps: int, n_paths: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        states = np.zeros((n_steps, n_paths), dtype=np.int64)
        weights = np.ones((n_steps, n_paths), dtype=np.float64)
        return states, weights


class MarkovRegime:
    """Markov-switching regime model.

    Delegates inner simulation loop to Numba kernel.
    """

    def __init__(self, config: RegimeConfig) -> None:
        self._config = config
        K = config.n_regimes

        if config.transition_matrix is not None:
            self._trans = np.asarray(
                config.transition_matrix, dtype=np.float64
            )
        else:
            # Default: symmetric transition matrix with 95% persistence
            self._trans = np.full((K, K), 0.05 / (K - 1))
            np.fill_diagonal(self._trans, 0.95)

        # Normalise rows
        self._trans /= self._trans.sum(axis=1, keepdims=True)
        self._cum_trans = np.cumsum(self._trans, axis=1)

        if config.initial_probabilities is not None:
            self._init_probs = np.asarray(
                config.initial_probabilities, dtype=np.float64
            )
        else:
            self._init_probs = np.ones(K) / K

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def n_regimes(self) -> int:
        return self._config.n_regimes

    def simulate_states(
        self, n_steps: int, n_paths: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate regime states and transition weights.

        Returns
        -------
        states : ndarray of int64, shape (T, M)
        transition_weights : ndarray of float64, shape (T, M)
            Weight for the current discrete regime. 1.0 = fully in regime,
            <1.0 during gradual transitions.
        """
        from synfin._numerics.regime_kernel import (
            markov_chain_simulate,
            compute_transition_weights,
        )

        uniforms = rng.random((n_steps, n_paths))
        initial_states = rng.choice(
            self.n_regimes,
            size=n_paths,
            p=self._init_probs,
        ).astype(np.int64)

        states = markov_chain_simulate(
            self._cum_trans, uniforms, initial_states
        )

        # Compute gradual transition weights
        tw_min = self._config.transition_window_min
        tw_max = self._config.transition_window_max
        instant_prob = self._config.transition_instant_prob

        if tw_min > 0 or tw_max > 0:
            uniforms_tw = rng.random((n_steps, n_paths))
            transition_weights = compute_transition_weights(
                states, uniforms_tw, tw_min, tw_max, instant_prob,
            )
        else:
            transition_weights = np.ones((n_steps, n_paths), dtype=np.float64)

        return states, transition_weights


# ── Factory ───────────────────────────────────────────────────────────────
def create_regime(config: RegimeConfig):
    """Factory: map config to regime implementation."""
    if not config.enabled or config.n_regimes <= 1:
        return SingleRegime(config)
    return MarkovRegime(config)
