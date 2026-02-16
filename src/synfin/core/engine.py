"""Univariate simulation engine.

Implements the unified model:
    r_t = mu_t(S_t) + sigma_t(S_t) * eps_t + J_t

Two code-paths:
    * **Fast path** (no regime switching): batch-generate innovations,
      run GARCH recursion, compute AR mean in a single time loop.
    * **Regime-switching path**: per-step parameter selection using the
      Numba regime-aware GARCH kernel.
"""

from __future__ import annotations

import numpy as np

from synfin.config import UnivariateConfig
from synfin.core.result import UnivariateResult
from synfin.components.innovations import create_innovation
from synfin.components.volatility import create_volatility
from synfin.components.mean import create_mean
from synfin.components.regimes import create_regime
from synfin.components.jumps import create_jump
from synfin.types import Float2D


class UnivariateEngine:
    """Simulation engine for a single asset's return process."""

    def __init__(self, config: UnivariateConfig) -> None:
        self.config = config

        # Validate GARCH stationarity
        config.volatility.validate()
        if config.regime.enabled:
            for rv in config.regime.regime_volatility:
                rv.validate()

        self._innovation = create_innovation(config.innovation)
        self._volatility = create_volatility(config.volatility)
        self._mean = create_mean(config.mean)
        self._regime = create_regime(config.regime)
        self._jump = create_jump(config.jump)

        # Per-regime innovation components (if configured)
        self._regime_innovations = []
        if config.regime.enabled and config.regime.regime_innovation:
            for innov_cfg in config.regime.regime_innovation:
                self._regime_innovations.append(create_innovation(innov_cfg))

    # ── Public API ────────────────────────────────────────────────────
    def simulate(self, seed: int | None = None) -> UnivariateResult:
        """Run the full simulation.

        Parameters
        ----------
        seed : int, optional
            Random seed.  Overrides ``config.seed`` if given.
        """
        rng = np.random.default_rng(seed if seed is not None else self.config.seed)
        T = self.config.n_steps
        M = self.config.n_paths

        # 1. Regime states
        regime_states = None
        transition_weights = None
        if self._regime.enabled:
            regime_states, transition_weights = self._regime.simulate_states(T, M, rng)

        # 2. Innovations (batch)
        if self._regime.enabled and self._regime_innovations:
            # Per-regime innovations: generate from each regime's distribution,
            # then select based on regime state
            eps = self._generate_regime_innovations(T, M, rng, regime_states)
        else:
            eps = self._innovation.sample(T, M, rng)

        # 3. Dispatch
        if not self._regime.enabled:
            return self._simulate_single_regime(eps, rng, regime_states)
        return self._simulate_regime_switching(eps, rng, regime_states, transition_weights)

    def simulate_with_innovations(
        self,
        innovations: Float2D,
        rng: np.random.Generator,
        regime_states: np.ndarray | None = None,
        transition_weights: np.ndarray | None = None,
    ) -> UnivariateResult:
        """Simulate using externally-supplied (copula-correlated) innovations.

        Called by ``PortfolioEngine`` to inject cross-asset dependence.
        """
        if regime_states is not None and self._regime.enabled:
            return self._simulate_regime_switching(innovations, rng, regime_states, transition_weights)
        return self._simulate_single_regime(innovations, rng, regime_states)

    # ── Per-regime innovation generation ────────────────────────────────
    def _generate_regime_innovations(
        self,
        T: int,
        M: int,
        rng: np.random.Generator,
        regime_states: np.ndarray,
    ) -> Float2D:
        """Generate innovations by sampling from each regime's distribution.

        For each (t, m), the innovation is drawn from the distribution
        corresponding to the active regime at that point.
        """
        K = len(self._regime_innovations)
        # Generate a full batch from each regime's distribution
        eps_per_regime = [innov.sample(T, M, rng) for innov in self._regime_innovations]
        # Select based on regime state
        eps = np.empty((T, M), dtype=np.float64)
        for k in range(K):
            mask = regime_states == k
            eps[mask] = eps_per_regime[k][mask]
        # For regimes beyond the configured innovations, fall back to top-level
        if K < self._regime.n_regimes:
            fallback = self._innovation.sample(T, M, rng)
            for k in range(K, self._regime.n_regimes):
                mask = regime_states == k
                eps[mask] = fallback[mask]
        return eps

    # ── Single-regime (fast path) ─────────────────────────────────────
    def _simulate_single_regime(
        self,
        eps: Float2D,
        rng: np.random.Generator,
        regime_states: np.ndarray | None,
    ) -> UnivariateResult:
        T, M = eps.shape

        # Volatility
        sigma0 = self.config.volatility.sigma_constant
        sigma = self._volatility.simulate(eps, sigma0)

        # Jumps
        jumps = self._jump.simulate(T, M, rng)

        # Mean + return assembly
        returns = np.empty((T, M), dtype=np.float64)
        mu = np.empty((T, M), dtype=np.float64)

        if not self._mean.enabled:
            # Fast path: constant mean — fully vectorized
            c = self._mean.conditional_mean_at(eps, 0)  # (M,) all same value
            mu[:] = c[np.newaxis, :]
            returns[:] = mu + sigma * eps + jumps
        else:
            # AR(p) needs sequential feedback loop
            for t in range(T):
                mu[t, :] = self._mean.conditional_mean_at(returns, t)
                returns[t, :] = mu[t, :] + sigma[t, :] * eps[t, :] + jumps[t, :]

        prices = 100.0 * np.exp(np.cumsum(returns, axis=0))

        return UnivariateResult(
            config=self.config,
            returns=returns,
            prices=prices,
            conditional_vol=sigma,
            conditional_mean=mu,
            innovations=eps,
            jumps=jumps,
            regime_states=regime_states,
        )

    # ── Regime-switching path ─────────────────────────────────────────
    def _simulate_regime_switching(
        self,
        eps: Float2D,
        rng: np.random.Generator,
        regime_states: np.ndarray | None,
        transition_weights: np.ndarray | None = None,
    ) -> UnivariateResult:
        T, M = eps.shape
        cfg = self.config

        # Build per-regime components
        K = cfg.regime.n_regimes
        regime_vols = [
            create_volatility(cfg.regime.regime_volatility[k])
            if k < len(cfg.regime.regime_volatility)
            else self._volatility
            for k in range(K)
        ]
        regime_means = [
            create_mean(cfg.regime.regime_mean[k])
            if k < len(cfg.regime.regime_mean)
            else self._mean
            for k in range(K)
        ]

        # Use Numba regime-aware GARCH kernel
        from synfin._numerics.garch_kernel import (
            gjr_garch_regime_loop,
            gjr_garch_transition_loop,
        )

        omegas = np.array([
            (cfg.regime.regime_volatility[k].omega
             if k < len(cfg.regime.regime_volatility)
             else cfg.volatility.omega)
            for k in range(K)
        ])
        alphas = np.array([
            (cfg.regime.regime_volatility[k].alpha
             if k < len(cfg.regime.regime_volatility)
             else cfg.volatility.alpha)
            for k in range(K)
        ])
        betas = np.array([
            (cfg.regime.regime_volatility[k].beta
             if k < len(cfg.regime.regime_volatility)
             else cfg.volatility.beta)
            for k in range(K)
        ])
        gammas = np.array([
            (cfg.regime.regime_volatility[k].gamma
             if k < len(cfg.regime.regime_volatility)
             else cfg.volatility.gamma)
            for k in range(K)
        ])

        sigma2 = np.empty((T, M), dtype=np.float64)

        # Use transition kernel if gradual transitions are configured
        has_gradual = (
            transition_weights is not None
            and cfg.regime.transition_window_max > 0
        )
        if has_gradual:
            gjr_garch_transition_loop(
                eps, sigma2, regime_states, transition_weights,
                omegas, alphas, betas, gammas,
                cfg.volatility.sigma_constant ** 2,
            )
        else:
            gjr_garch_regime_loop(
                eps, sigma2, regime_states,
                omegas, alphas, betas, gammas,
                cfg.volatility.sigma_constant ** 2,
            )
        sigma = np.sqrt(sigma2)

        # Jumps
        jumps = self._jump.simulate(T, M, rng)

        # Mean + return assembly with regime-dependent mean
        returns = np.empty((T, M), dtype=np.float64)
        mu = np.empty((T, M), dtype=np.float64)

        for t in range(T):
            # Vectorise across paths: group by regime
            mu_t = np.empty(M, dtype=np.float64)
            for k in range(K):
                mask = regime_states[t, :] == k
                if mask.any():
                    mu_t[mask] = regime_means[k].conditional_mean_at(returns, t)[mask]
            mu[t, :] = mu_t
            returns[t, :] = mu_t + sigma[t, :] * eps[t, :] + jumps[t, :]

        prices = 100.0 * np.exp(np.cumsum(returns, axis=0))

        return UnivariateResult(
            config=self.config,
            returns=returns,
            prices=prices,
            conditional_vol=sigma,
            conditional_mean=mu,
            innovations=eps,
            jumps=jumps,
            regime_states=regime_states,
        )
