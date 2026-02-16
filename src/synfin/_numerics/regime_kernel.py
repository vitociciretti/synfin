"""Numba-accelerated Markov chain simulation and transition weights.

Time complexity  : O(T * K) per path (K = number of regimes).
Space complexity : O(T * M) for the output state array.
Path parallelism via ``prange``.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def markov_chain_simulate(
    cum_trans: np.ndarray,
    uniforms: np.ndarray,
    initial_states: np.ndarray,
) -> np.ndarray:
    """Simulate Markov chain paths.

    Parameters
    ----------
    cum_trans : ndarray, shape (K, K)
        Cumulative transition matrix.
        ``cum_trans[i, j] = P(S_t <= j | S_{t-1} = i)``.
    uniforms : ndarray, shape (T, M)
        Pre-drawn U(0, 1) random variables.
    initial_states : ndarray of int64, shape (M,)
        Initial regime for each path.

    Returns
    -------
    ndarray of int64, shape (T, M)
        Regime state sequence.
    """
    T = uniforms.shape[0]
    M = uniforms.shape[1]
    K = cum_trans.shape[0]
    states = np.empty((T, M), dtype=np.int64)

    for p in prange(M):
        states[0, p] = initial_states[p]
        for t in range(1, T):
            prev = states[t - 1, p]
            u = uniforms[t, p]
            new_state = K - 1
            for k in range(K):
                if u <= cum_trans[prev, k]:
                    new_state = k
                    break
            states[t, p] = new_state

    return states


@njit(cache=True, parallel=True)
def compute_transition_weights(
    states: np.ndarray,
    uniforms_tw: np.ndarray,
    tw_min: int,
    tw_max: int,
    instant_prob: float,
) -> np.ndarray:
    """Compute smooth transition weights for gradual regime switching.

    For each regime switch, draws a random transition window length and
    linearly interpolates from old regime weight to new regime weight.

    Parameters
    ----------
    states : ndarray of int64, shape (T, M)
        Discrete regime states from ``markov_chain_simulate``.
    uniforms_tw : ndarray, shape (T, M)
        Pre-drawn U(0,1) for transition window randomisation.
    tw_min : int
        Minimum transition window length (inclusive).
    tw_max : int
        Maximum transition window length (inclusive).
    instant_prob : float
        Probability that a switch is instant (no gradual transition).

    Returns
    -------
    ndarray of float64, shape (T, M)
        Weight for the *new* regime at each time step.
        1.0 = fully in current discrete state, 0.0 during transition start.
        For instant switches or when tw_min == tw_max == 0, always 1.0.
    """
    T = states.shape[0]
    M = states.shape[1]
    weights = np.ones((T, M), dtype=np.float64)

    if tw_min <= 0 and tw_max <= 0:
        return weights

    for p in prange(M):
        # Track ongoing transition for this path
        in_transition = False
        trans_remaining = 0
        trans_length = 0

        for t in range(1, T):
            if states[t, p] != states[t - 1, p]:
                # New switch detected
                u = uniforms_tw[t, p]
                if u < instant_prob:
                    # Instant switch — no gradual transition
                    in_transition = False
                    trans_remaining = 0
                else:
                    # Draw transition window length
                    u2 = (u - instant_prob) / (1.0 - instant_prob)
                    trans_length = tw_min + int(u2 * (tw_max - tw_min + 1))
                    if trans_length > tw_max:
                        trans_length = tw_max
                    if trans_length < 1:
                        trans_length = 1
                    in_transition = True
                    trans_remaining = trans_length

            if in_transition and trans_remaining > 0:
                # Linear ramp: 0 at start of transition → 1 at end
                progress = 1.0 - (trans_remaining / trans_length)
                weights[t, p] = progress
                trans_remaining -= 1
                if trans_remaining <= 0:
                    in_transition = False

    return weights
