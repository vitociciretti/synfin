from __future__ import annotations
import numpy as np
from synfin.config import FactorModelConfig
from synfin.types import Float2D, Float3D

class FactorModel:
    def __init__(self, config: FactorModelConfig) -> None:
        self._config = config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def simulate_factors(
        self,
        T: int,
        M: int,
        rng: np.random.Generator,
    ) -> Float3D:
        """Simulate i.i.d. standard normal factors.

        Returns
        -------
        factors : ndarray, shape (K, T, M)
            K factor series, each (T, M).
        """
        K = self._config.n_factors
        factors = np.empty((K, T, M), dtype=np.float64)
        for k in range(K):
            factors[k] = rng.standard_normal((T, M))
        return factors

    @staticmethod
    def compose_returns(
        factors: Float3D,
        idio_noise: Float3D,
        loadings: np.ndarray,
    ) -> Float3D:
        # factors: (K, T, M), loadings: (N, K), idio: (N, T, M)
        # r_it = beta_i . F_t + eps_it
        systematic = np.einsum("nk,ktm->ntm", loadings, factors)
        return systematic + idio_noise

    @staticmethod
    def compose_returns_regime(
        factors: Float3D,
        idio_noise: Float3D,
        regime_loadings: tuple[np.ndarray, ...],
        regime_states: np.ndarray,
        transition_weights: np.ndarray | None = None,
    ) -> Float3D:
        """Compose returns with regime-dependent factor loadings.

        Parameters
        ----------
        factors : (K, T, M)
        idio_noise : (N, T, M)
        regime_loadings : tuple of (N, K) arrays, one per regime
        regime_states : (T, M) int array of discrete regime indices
        transition_weights : (T, M) float array, optional.
            Weight for the *current* discrete regime (1.0 = fully in that
            regime). During gradual transitions, the effective loading is
            interpolated between the previous and current regime.

        Returns
        -------
        returns : (N, T, M)
        """
        K, T, M = factors.shape
        N = idio_noise.shape[0]
        n_regimes = len(regime_loadings)

        # Pre-compute systematic component for each regime: (n_regimes, N, T, M)
        sys_per_regime = np.stack(
            [np.einsum("nk,ktm->ntm", regime_loadings[r], factors)
             for r in range(n_regimes)],
            axis=0,
        )  # (n_regimes, N, T, M)

        if transition_weights is None or np.all(transition_weights == 1.0):
            # Fast path: discrete switching, no interpolation
            systematic = np.zeros((N, T, M), dtype=np.float64)
            for r in range(n_regimes):
                mask = (regime_states == r)  # (T, M)
                systematic += sys_per_regime[r] * mask[np.newaxis, :, :]
        else:
            # Gradual transitions: interpolate between prev and current regime
            systematic = np.zeros((N, T, M), dtype=np.float64)
            w = transition_weights  # (T, M), weight for current regime

            # Detect the "previous regime" for interpolation during transitions
            prev_states = np.roll(regime_states, 1, axis=0)
            prev_states[0, :] = regime_states[0, :]

            for t in range(T):
                curr = regime_states[t, :]   # (M,)
                prev = prev_states[t, :]     # (M,)
                wt = w[t, :]                 # (M,)

                for m_idx in range(M):
                    c, p, ww = int(curr[m_idx]), int(prev[m_idx]), wt[m_idx]
                    systematic[:, t, m_idx] = (
                        ww * sys_per_regime[c, :, t, m_idx]
                        + (1.0 - ww) * sys_per_regime[p, :, t, m_idx]
                    )

        return systematic + idio_noise
