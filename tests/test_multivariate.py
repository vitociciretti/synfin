"""Tests for multivariate components: correlation, shock, copula, and portfolio engine."""

import numpy as np
import pytest
from scipy import stats

from synfin.multivariate.correlation import CorrelationMatrix
from synfin.multivariate.shock import CorrelationShock
from synfin.multivariate.copula import GaussianCopula, StudentTCopula, create_copula
from synfin.core.portfolio_engine import PortfolioEngine
from synfin.config import (
    CopulaConfig,
    CorrelationShockConfig,
    InnovationConfig,
    PortfolioConfig,
    UnivariateConfig,
    VolatilityConfig,
    MeanConfig,
    RegimeConfig,
    JumpConfig,
)
from synfin.types import CopulaType, InnovationType, VolatilityType


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def identity_5():
    return np.eye(5)


@pytest.fixture
def equicorr_5():
    """5x5 equicorrelation matrix with rho=0.4."""
    rho = 0.4
    R = np.full((5, 5), rho)
    np.fill_diagonal(R, 1.0)
    return R


# ===========================================================================
# CorrelationMatrix tests
# ===========================================================================
class TestCorrelationMatrix:
    """Test static correlation matrix utilities."""

    def test_marchenko_pastur_bounds(self):
        N, T = 10, 500
        lmin, lmax = CorrelationMatrix.marchenko_pastur_bounds(N, T)
        assert lmin >= 0.0
        assert lmax > lmin
        # For N/T = 0.02, bounds should be around (1-sqrt(0.02))^2, (1+sqrt(0.02))^2
        q = N / T
        expected_max = (1.0 + np.sqrt(q)) ** 2
        assert lmax == pytest.approx(expected_max, rel=1e-10)

    def test_nearest_psd(self):
        """Perturb a valid matrix to make it non-PSD, then project back."""
        R = np.eye(4)
        # Add perturbation that breaks PSD
        perturbed = R.copy()
        perturbed[0, 1] = 1.5
        perturbed[1, 0] = 1.5
        eigvals_before = np.linalg.eigvalsh(perturbed)
        assert eigvals_before.min() < 0, "Perturbed matrix should be non-PSD"

        fixed = CorrelationMatrix.nearest_psd(perturbed)
        eigvals_after = np.linalg.eigvalsh(fixed)
        assert eigvals_after.min() >= -1e-10, "Projected matrix must be PSD"
        np.testing.assert_allclose(np.diag(fixed), 1.0, atol=1e-8)

    def test_validate_identity(self, identity_5):
        report = CorrelationMatrix.validate_correlation_matrix(identity_5)
        assert report["symmetric"] is True
        assert report["unit_diagonal"] is True
        assert report["positive_semidefinite"] is True
        assert report["bounded"] is True
        assert report["condition_number"] == pytest.approx(1.0, abs=1e-8)

    def test_classify_eigenvalues(self, equicorr_5):
        eigvals = np.linalg.eigvalsh(equicorr_5)
        N = 5
        T = 500
        signal_idx, noise_idx = CorrelationMatrix.classify_eigenvalues(
            eigvals, N, T
        )
        # The dominant eigenvalue of equicorrelation should be signal
        assert len(signal_idx) >= 1
        assert len(signal_idx) + len(noise_idx) == N


# ===========================================================================
# CorrelationShock tests
# ===========================================================================
class TestCorrelationShock:
    """Test eigenvalue-based correlation shock."""

    def test_shock_disabled(self, equicorr_5):
        cfg = CorrelationShockConfig(enabled=False)
        shock = CorrelationShock(cfg)
        result = shock.apply(equicorr_5)
        np.testing.assert_array_equal(result, equicorr_5)

    def test_shock_applied(self, equicorr_5):
        cfg = CorrelationShockConfig(
            enabled=True, shock_magnitude=0.5, target_eigenvalues="signal"
        )
        shock = CorrelationShock(cfg)
        result = shock.apply(equicorr_5)
        # Shocked matrix should differ from input
        assert not np.allclose(result, equicorr_5)

    def test_shock_preserves_psd(self, equicorr_5):
        cfg = CorrelationShockConfig(
            enabled=True, shock_magnitude=1.0, target_eigenvalues="all"
        )
        shock = CorrelationShock(cfg)
        result = shock.apply(equicorr_5)
        eigvals = np.linalg.eigvalsh(result)
        assert eigvals.min() >= -1e-10, "Shocked matrix must remain PSD"

    def test_shock_unit_diagonal(self, equicorr_5):
        cfg = CorrelationShockConfig(
            enabled=True, shock_magnitude=0.5, target_eigenvalues="signal"
        )
        shock = CorrelationShock(cfg)
        result = shock.apply(equicorr_5)
        np.testing.assert_allclose(np.diag(result), 1.0, atol=1e-8)


# ===========================================================================
# Copula tests
# ===========================================================================
class TestCopula:
    """Test Gaussian and Student-t copula samplers."""

    def test_gaussian_copula_uniform_marginals(self, rng, identity_5):
        copula = GaussianCopula(identity_5)
        n_assets, n_samples = 5, 5000
        u = copula.sample(n_assets, n_samples, rng)
        assert u.shape == (n_assets, n_samples)
        # Each marginal should be approximately Uniform(0, 1)
        for i in range(n_assets):
            ks_stat, ks_p = stats.kstest(u[i, :], "uniform")
            assert ks_p > 0.001, (
                f"Marginal {i} failed KS test for uniformity "
                f"(p={ks_p:.4f})"
            )

    def test_student_t_copula_shape(self, rng, equicorr_5):
        copula = StudentTCopula(equicorr_5, dof=6.0)
        n_assets, n_samples = 5, 2000
        u = copula.sample(n_assets, n_samples, rng)
        assert u.shape == (n_assets, n_samples)
        # All values should be in (0, 1)
        assert np.all(u > 0) and np.all(u < 1)


# ===========================================================================
# PortfolioEngine tests
# ===========================================================================
class TestPortfolioEngine:
    """Test multi-asset portfolio simulation."""

    @pytest.fixture
    def small_portfolio_config(self):
        n_assets = 3
        n_steps = 252
        n_paths = 20
        names = tuple(f"A{i}" for i in range(n_assets))
        configs = tuple(
            UnivariateConfig(
                innovation=InnovationConfig(
                    enabled=True,
                    distribution=InnovationType.SKEWED_T,
                    nu=6.0,
                    lam=-0.1,
                ),
                volatility=VolatilityConfig(
                    enabled=True,
                    model=VolatilityType.GJR_GARCH,
                    omega=2e-6,
                    alpha=0.05,
                    beta=0.90,
                    gamma=0.04,
                    sigma_constant=0.01,
                ),
                mean=MeanConfig(enabled=False, c=0.0),
                regime=RegimeConfig(enabled=False),
                jump=JumpConfig(enabled=False),
                n_steps=n_steps,
                n_paths=n_paths,
            )
            for _ in range(n_assets)
        )
        rho = 0.4
        corr = np.full((n_assets, n_assets), rho)
        np.fill_diagonal(corr, 1.0)

        return PortfolioConfig(
            asset_names=names,
            asset_configs=configs,
            correlation_matrix=corr,
            copula=CopulaConfig(
                enabled=True,
                copula_type=CopulaType.STUDENT_T,
                dof=8.0,
            ),
            correlation_shock=CorrelationShockConfig(enabled=False),
            n_steps=n_steps,
            n_paths=n_paths,
            seed=42,
        )

    def test_portfolio_simulate_shape(self, small_portfolio_config):
        engine = PortfolioEngine(small_portfolio_config)
        result = engine.simulate()
        N = len(small_portfolio_config.asset_configs)
        T = small_portfolio_config.n_steps
        M = small_portfolio_config.n_paths
        assert result.returns_panel.shape == (N, T, M)
        assert result.n_assets == N
        assert result.n_steps == T
        assert result.n_paths == M

    def test_portfolio_correlation_structure(self, rng):
        """Realized cross-asset correlation should be close to the input matrix."""
        n_assets = 3
        n_steps = 2520  # 10 years for stable correlation estimate
        n_paths = 30
        rho = 0.5
        corr = np.full((n_assets, n_assets), rho)
        np.fill_diagonal(corr, 1.0)

        names = tuple(f"A{i}" for i in range(n_assets))
        configs = tuple(
            UnivariateConfig(
                innovation=InnovationConfig(enabled=False),
                volatility=VolatilityConfig(
                    enabled=False, sigma_constant=0.01
                ),
                mean=MeanConfig(enabled=False, c=0.0),
                regime=RegimeConfig(enabled=False),
                jump=JumpConfig(enabled=False),
                n_steps=n_steps,
                n_paths=n_paths,
            )
            for _ in range(n_assets)
        )
        pcfg = PortfolioConfig(
            asset_names=names,
            asset_configs=configs,
            correlation_matrix=corr,
            copula=CopulaConfig(
                enabled=True,
                copula_type=CopulaType.GAUSSIAN,
            ),
            correlation_shock=CorrelationShockConfig(enabled=False),
            n_steps=n_steps,
            n_paths=n_paths,
            seed=42,
        )
        engine = PortfolioEngine(pcfg)
        result = engine.simulate()

        # Compute average realized correlation across paths
        realized_corrs = []
        for m in range(n_paths):
            panel = result.returns_panel[:, :, m]  # (N, T)
            realized_corrs.append(np.corrcoef(panel))
        mean_realized = np.mean(realized_corrs, axis=0)

        # Off-diagonal elements should be close to rho
        mask = ~np.eye(n_assets, dtype=bool)
        mean_offdiag = mean_realized[mask].mean()
        assert mean_offdiag == pytest.approx(rho, abs=0.15), (
            f"Mean realized off-diagonal correlation {mean_offdiag:.3f} "
            f"should be near {rho}"
        )

    def test_factor_model_path(self):
        """Factor-model branch in PortfolioEngine should produce valid output."""
        from synfin.config import FactorModelConfig

        n_assets = 3
        n_steps = 252
        n_paths = 10
        n_factors = 2

        names = tuple(f"A{i}" for i in range(n_assets))
        configs = tuple(
            UnivariateConfig(
                innovation=InnovationConfig(enabled=False),
                volatility=VolatilityConfig(enabled=False, sigma_constant=0.01),
                mean=MeanConfig(enabled=False, c=0.0),
                regime=RegimeConfig(enabled=False),
                jump=JumpConfig(enabled=False),
                n_steps=n_steps,
                n_paths=n_paths,
            )
            for _ in range(n_assets)
        )
        loadings = np.array([
            [0.8, 0.2],
            [0.5, 0.5],
            [0.3, 0.7],
        ])

        pcfg = PortfolioConfig(
            asset_names=names,
            asset_configs=configs,
            correlation_matrix=np.eye(n_assets),
            copula=CopulaConfig(enabled=True, copula_type=CopulaType.GAUSSIAN),
            correlation_shock=CorrelationShockConfig(enabled=False),
            factor_model=FactorModelConfig(enabled=True, n_factors=n_factors),
            factor_loadings=loadings,
            n_steps=n_steps,
            n_paths=n_paths,
            seed=42,
        )
        engine = PortfolioEngine(pcfg)
        result = engine.simulate()

        assert result.returns_panel.shape == (n_assets, n_steps, n_paths)
        assert len(result.asset_results) == n_assets
        assert np.all(np.isfinite(result.returns_panel))

    def test_regime_factor_model_shape(self):
        """Regime-dependent factor loadings should produce valid output."""
        from synfin.config import FactorModelConfig

        n_assets = 5
        n_steps = 504
        n_paths = 10
        n_factors = 2

        names = tuple(f"A{i}" for i in range(n_assets))
        configs = tuple(
            UnivariateConfig(
                innovation=InnovationConfig(enabled=False),
                volatility=VolatilityConfig(enabled=False, sigma_constant=0.01),
                mean=MeanConfig(enabled=False, c=0.0),
                regime=RegimeConfig(enabled=False),
                jump=JumpConfig(enabled=False),
                n_steps=n_steps,
                n_paths=n_paths,
            )
            for _ in range(n_assets)
        )
        rng = np.random.default_rng(42)
        loadings_calm = rng.standard_normal((n_assets, n_factors)) * 0.3
        loadings_stress = rng.standard_normal((n_assets, n_factors)) * 1.5

        pcfg = PortfolioConfig(
            asset_names=names,
            asset_configs=configs,
            correlation_matrix=np.eye(n_assets),
            copula=CopulaConfig(enabled=True, copula_type=CopulaType.GAUSSIAN),
            correlation_shock=CorrelationShockConfig(enabled=False),
            factor_model=FactorModelConfig(enabled=True, n_factors=n_factors),
            factor_loadings=loadings_calm,
            regime_factor_loadings=(loadings_calm, loadings_stress),
            n_steps=n_steps,
            n_paths=n_paths,
            seed=42,
        )
        engine = PortfolioEngine(pcfg)
        result = engine.simulate()

        assert result.returns_panel.shape == (n_assets, n_steps, n_paths)
        assert result.regime_states is not None
        assert result.regime_states.shape == (n_steps, n_paths)
        assert np.all(np.isfinite(result.returns_panel))

    def test_regime_factor_model_correlation_shift(self):
        """Correlations should genuinely differ between regimes."""
        from synfin.config import FactorModelConfig

        n_assets = 10
        n_steps = 5040  # long for stable correlation estimates
        n_paths = 1
        n_factors = 2

        names = tuple(f"A{i}" for i in range(n_assets))
        # No GARCH, no jumps — pure factor model for clean test
        configs = tuple(
            UnivariateConfig(
                innovation=InnovationConfig(enabled=False),
                volatility=VolatilityConfig(enabled=False, sigma_constant=0.01),
                mean=MeanConfig(enabled=False, c=0.0),
                regime=RegimeConfig(enabled=False),
                jump=JumpConfig(enabled=False),
                n_steps=n_steps,
                n_paths=n_paths,
            )
            for _ in range(n_assets)
        )
        # Calm: weak diverse loadings → low cross-correlation
        rng_t = np.random.default_rng(123)
        loadings_calm = rng_t.standard_normal((n_assets, n_factors)) * 0.1

        # Stress: strong uniform loadings → high cross-correlation
        loadings_stress = np.ones((n_assets, n_factors)) * 1.5

        # Transition matrix: ~50% time in each regime
        P = np.array([[0.98, 0.02], [0.02, 0.98]])

        pcfg = PortfolioConfig(
            asset_names=names,
            asset_configs=tuple(
                UnivariateConfig(
                    innovation=InnovationConfig(enabled=False),
                    volatility=VolatilityConfig(enabled=False, sigma_constant=0.01),
                    mean=MeanConfig(enabled=False, c=0.0),
                    regime=RegimeConfig(
                        enabled=True, n_regimes=2,
                        transition_matrix=P,
                        regime_volatility=(
                            VolatilityConfig(enabled=False, sigma_constant=0.01),
                            VolatilityConfig(enabled=False, sigma_constant=0.01),
                        ),
                    ),
                    jump=JumpConfig(enabled=False),
                    n_steps=n_steps,
                    n_paths=n_paths,
                )
                for _ in range(n_assets)
            ),
            correlation_matrix=np.eye(n_assets),
            copula=CopulaConfig(enabled=True, copula_type=CopulaType.GAUSSIAN),
            correlation_shock=CorrelationShockConfig(enabled=False),
            factor_model=FactorModelConfig(enabled=True, n_factors=n_factors),
            factor_loadings=loadings_calm,
            regime_factor_loadings=(loadings_calm, loadings_stress),
            n_steps=n_steps,
            n_paths=n_paths,
            seed=42,
        )
        engine = PortfolioEngine(pcfg)
        result = engine.simulate()

        panel = result.returns_panel[:, :, 0]  # (N, T)
        states = result.regime_states[:, 0]     # (T,)

        # Compute correlation in each regime
        calm_mask = states == 0
        stress_mask = states == 1

        if calm_mask.sum() > 50 and stress_mask.sum() > 50:
            R_calm = np.corrcoef(panel[:, calm_mask])
            R_stress = np.corrcoef(panel[:, stress_mask])

            # Off-diagonal mean correlations
            mask = ~np.eye(n_assets, dtype=bool)
            mean_corr_calm = R_calm[mask].mean()
            mean_corr_stress = R_stress[mask].mean()

            # Stress correlations should be substantially higher
            assert mean_corr_stress > mean_corr_calm + 0.1, (
                f"Stress correlation ({mean_corr_stress:.3f}) should be "
                f"substantially higher than calm ({mean_corr_calm:.3f})"
            )


# ===========================================================================
# Correlation matrix sanitization tests
# ===========================================================================
class TestSanitizeCorr:
    """Test that CorrelationMatrix.sanitize repairs broken matrices."""

    def test_valid_matrix_unchanged(self):
        from synfin.multivariate.correlation import CorrelationMatrix
        R = np.eye(3)
        result = CorrelationMatrix.sanitize(R)
        np.testing.assert_array_equal(result, R)

    def test_non_psd_repaired(self):
        from synfin.multivariate.correlation import CorrelationMatrix
        R = np.eye(3)
        R[0, 1] = 1.5
        R[1, 0] = 1.5
        assert np.linalg.eigvalsh(R).min() < 0  # non-PSD

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed = CorrelationMatrix.sanitize(R)

        eigvals = np.linalg.eigvalsh(fixed)
        assert eigvals.min() >= -1e-10
        np.testing.assert_allclose(np.diag(fixed), 1.0, atol=1e-8)
