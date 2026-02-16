"""Jump processes: compound Poisson with Gaussian sizes.

Merton (1976) jump-diffusion:
    J_t = sum_{i=1}^{N_t} Y_i
    N_t ~ Poisson(lambda_j)
    Y_i ~ N(mu_j, sigma_j)
"""

from __future__ import annotations

import numpy as np

from synfin.config import JumpConfig
from synfin.types import Float2D, JumpType


class NoJump:
    """No jumps (J_t = 0)."""

    def __init__(self, config: JumpConfig) -> None:
        self._config = config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def simulate(
        self, n_steps: int, n_paths: int, rng: np.random.Generator
    ) -> Float2D:
        return np.zeros((n_steps, n_paths), dtype=np.float64)


class PoissonGaussianJump:
    """Compound Poisson process with Gaussian jump sizes.

    Vectorised implementation: pre-draw the maximum number of jumps
    then mask-and-sum.
    """

    def __init__(self, config: JumpConfig) -> None:
        self._config = config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def simulate(
        self, n_steps: int, n_paths: int, rng: np.random.Generator
    ) -> Float2D:
        lam = self._config.lambda_j
        mu = self._config.mu_j
        sig = self._config.sigma_j

        # Number of jumps at each (t, path)
        n_jumps = rng.poisson(lam, (n_steps, n_paths))
        max_jumps = int(n_jumps.max()) if n_jumps.max() > 0 else 0

        if max_jumps == 0:
            return np.zeros((n_steps, n_paths), dtype=np.float64)

        # Pre-draw all possible jump sizes
        all_sizes = rng.normal(mu, sig, (n_steps, n_paths, max_jumps))

        # Mask: only sum the first n_jumps[t, p] sizes
        idx = np.arange(max_jumps)[np.newaxis, np.newaxis, :]  # (1, 1, max_jumps)
        mask = idx < n_jumps[:, :, np.newaxis]  # (T, M, max_jumps)
        all_sizes[~mask] = 0.0

        return all_sizes.sum(axis=2)


# ── Factory ───────────────────────────────────────────────────────────────
def create_jump(config: JumpConfig):
    """Factory: map config to jump implementation."""
    if not config.enabled or config.lambda_j <= 0.0:
        return NoJump(config)
    if config.jump_type == JumpType.POISSON_GAUSSIAN:
        return PoissonGaussianJump(config)
    if config.jump_type == JumpType.KOU:
        raise NotImplementedError(
            "Kou double-exponential jumps are not yet implemented. "
            "Use POISSON_GAUSSIAN."
        )
    if config.jump_type == JumpType.HAWKES:
        raise NotImplementedError(
            "Hawkes self-exciting jumps are not yet implemented. "
            "Use POISSON_GAUSSIAN."
        )
    raise ValueError(f"Unsupported jump type: {config.jump_type}")
