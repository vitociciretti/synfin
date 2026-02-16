from __future__ import annotations
import warnings
import numpy as np
from scipy import stats
from synfin.config import PortfolioConfig
from synfin.core.result import UnivariateResult, PortfolioResult
from synfin.core.engine import UnivariateEngine
from synfin.multivariate.correlation import CorrelationMatrix
from synfin.multivariate.shock import CorrelationShock
from synfin.multivariate.copula import create_copula
from synfin.multivariate.common_jumps import CommonJumpGenerator
from synfin.multivariate.factor_model import FactorModel
from synfin.components.innovations import create_innovation
from synfin.components.regimes import create_regime
from synfin.types import Float3D


def _sanitize_corr(R: np.ndarray) -> np.ndarray:
    """Validate and repair a correlation matrix if necessary."""
    report = CorrelationMatrix.validate_correlation_matrix(R)
    if not report["positive_semidefinite"] or not report["unit_diagonal"]:
        warnings.warn(
            "Correlation matrix is not valid PSD with unit diagonal — "
            "projecting to nearest valid correlation matrix.",
            stacklevel=2,
        )
        R = CorrelationMatrix.nearest_psd(R)
    return R


class PortfolioEngine:
    def __init__(self, config: PortfolioConfig) -> None:
        self.config = config
        N = len(config.asset_configs)
        self._engines = [UnivariateEngine(c) for c in config.asset_configs]
        if config.correlation_matrix is not None:
            self._R = _sanitize_corr(
                np.array(config.correlation_matrix, dtype=np.float64)
            )
        else:
            self._R = np.eye(N, dtype=np.float64)
        self._shock = CorrelationShock(config.correlation_shock)
        self._common_jump = CommonJumpGenerator(config.common_jump)
        self._factor_model = FactorModel(config.factor_model)

    def simulate(self, seed: int | None = None) -> PortfolioResult:
        cfg = self.config
        rng = np.random.default_rng(seed if seed is not None else cfg.seed)
        N = len(cfg.asset_configs)
        T = cfg.n_steps
        M = cfg.n_paths

        # Factor-model path: if enabled, use factor + idio decomposition
        if self._factor_model.enabled and cfg.factor_loadings is not None:
            return self._simulate_factor_model(N, T, M, rng)

        # 1. Apply correlation shock
        R = self._shock.apply(self._R, t_samples=T) if self._shock.enabled else self._R.copy()

        # 2. Generate shared regime states
        shared_regime = None
        shared_transition_weights = None
        if any(e._regime.enabled for e in self._engines):
            regime_comp = create_regime(cfg.asset_configs[0].regime)
            shared_regime, shared_transition_weights = regime_comp.simulate_states(T, M, rng)

        # 3. Sample copula -> correlated uniforms (N, T*M)
        copula = create_copula(cfg.copula, R)
        n_total = T * M
        corr_uniforms = copula.sample(N, n_total, rng)  # (N, T*M)

        # 4. Transform uniforms to marginal innovations via ppf
        innovations_list = []
        for i in range(N):
            u_i = corr_uniforms[i, :].reshape(T, M)  # (T, M)
            innov_comp = create_innovation(cfg.asset_configs[i].innovation)
            eps_i = innov_comp.ppf(u_i)  # (T, M)
            innovations_list.append(eps_i)

        # 5. Run per-asset univariate engines with injected innovations
        asset_results = []
        for i in range(N):
            sub_rng = np.random.default_rng(rng.integers(0, 2**63))
            result_i = self._engines[i].simulate_with_innovations(
                innovations_list[i], sub_rng, shared_regime, shared_transition_weights
            )
            asset_results.append(result_i)

        # 6. Add common jumps
        if self._common_jump.enabled:
            common_j = self._common_jump.simulate_common(T, M, rng)
            betas = cfg.common_jump_betas
            if betas is None:
                betas = np.ones(N)
            for i in range(N):
                idio_j = self._common_jump.simulate_idio(T, M, rng)
                total_jump = betas[i] * common_j + idio_j
                asset_results[i] = UnivariateResult(
                    config=asset_results[i].config,
                    returns=asset_results[i].returns + total_jump,
                    prices=100.0 * np.exp(np.cumsum(
                        asset_results[i].returns + total_jump, axis=0)),
                    conditional_vol=asset_results[i].conditional_vol,
                    conditional_mean=asset_results[i].conditional_mean,
                    innovations=asset_results[i].innovations,
                    jumps=asset_results[i].jumps + total_jump,
                    regime_states=asset_results[i].regime_states,
                )

        # 7. Assemble returns panel (N, T, M)
        panel = np.stack([r.returns for r in asset_results], axis=0)

        return PortfolioResult(
            config=cfg,
            asset_results=tuple(asset_results),
            returns_panel=panel,
            correlation_matrix=R,
            regime_states=shared_regime,
        )

    def _simulate_factor_model(
        self, N: int, T: int, M: int, rng: np.random.Generator,
    ) -> PortfolioResult:
        """Factor-driven simulation: r_it = beta_i' F_t + eps_it."""
        cfg = self.config

        # 1. Simulate common factors (K, T, M)
        factors = self._factor_model.simulate_factors(T=T, M=M, rng=rng)

        # 2. Per-asset idiosyncratic returns via UnivariateEngine
        idio_results = []
        for i in range(N):
            sub_seed = int(rng.integers(0, 2**63))
            idio_results.append(self._engines[i].simulate(seed=sub_seed))

        idio_noise = np.stack(
            [r.returns for r in idio_results], axis=0,
        )  # (N, T, M)

        # 3. Compose: r = beta * F + eps
        panel = FactorModel.compose_returns(
            factors=factors,
            idio_noise=idio_noise,
            loadings=cfg.factor_loadings,
        )  # (N, T, M)

        # 4. Build per-asset UnivariateResult wrappers
        asset_results = []
        for i in range(N):
            returns_i = panel[i]  # (T, M)
            prices_i = 100.0 * np.exp(np.cumsum(returns_i, axis=0))
            asset_results.append(UnivariateResult(
                config=idio_results[i].config,
                returns=returns_i,
                prices=prices_i,
                conditional_vol=idio_results[i].conditional_vol,
                conditional_mean=idio_results[i].conditional_mean,
                innovations=idio_results[i].innovations,
                jumps=idio_results[i].jumps,
                regime_states=idio_results[i].regime_states,
            ))

        # Correlation matrix from factor structure
        R = self._R.copy()

        return PortfolioResult(
            config=cfg,
            asset_results=tuple(asset_results),
            returns_panel=panel,
            correlation_matrix=R,
            regime_states=None,
        )
