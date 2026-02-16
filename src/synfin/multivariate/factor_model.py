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
