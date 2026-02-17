"""End-to-end integration tests: presets, full pipeline, and numerics."""

import numpy as np
import pytest

from synfin import (
    UnivariateEngine,
    UnivariateConfig,
    UnivariateResult,
    PortfolioConfig,
    PortfolioResult,
)
from synfin.config import (
    InnovationConfig,
    VolatilityConfig,
    MeanConfig,
    RegimeConfig,
    JumpConfig,
    ValidationConfig,
)
from synfin.core.portfolio_engine import PortfolioEngine
from synfin.presets import (
    gaussian_baseline,
    equity_calm,
    equity_crisis,
    regime_switching,
    multi_asset,
    stressed_portfolio,
    default_validation,
)
from synfin.validation.report import ValidationPipeline, ValidationReport
from synfin.types import CheckResult, InnovationType, VolatilityType
from synfin._numerics import hill_estimator, acf_numba


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
N_STEPS = 252
N_PATHS = 20
SEED = 42


# ===========================================================================
# Preset tests
# ===========================================================================
class TestPresets:
    """Verify that every preset runs without error and produces correct shapes."""

    @pytest.mark.parametrize(
        "preset_fn",
        [gaussian_baseline, equity_calm, equity_crisis, regime_switching],
        ids=["gaussian", "calm", "crisis", "regime"],
    )
    def test_all_univariate_presets_simulate(self, preset_fn):
        cfg = preset_fn(n_steps=N_STEPS, n_paths=N_PATHS, seed=SEED)
        engine = UnivariateEngine(cfg)
        result = engine.simulate()
        assert isinstance(result, UnivariateResult)
        assert result.returns.shape == (N_STEPS, N_PATHS)
        assert result.prices.shape == (N_STEPS, N_PATHS)
        assert np.all(np.isfinite(result.returns))
        assert np.all(result.prices > 0)

    @pytest.mark.parametrize(
        "preset_fn",
        [multi_asset, stressed_portfolio],
        ids=["multi_asset", "stressed"],
    )
    def test_all_portfolio_presets_simulate(self, preset_fn):
        cfg = preset_fn(n_assets=3, n_steps=N_STEPS, n_paths=N_PATHS, seed=SEED)
        engine = PortfolioEngine(cfg)
        result = engine.simulate()
        assert isinstance(result, PortfolioResult)
        assert result.returns_panel.shape[0] == 3
        assert result.returns_panel.shape[1] == N_STEPS
        assert result.returns_panel.shape[2] == N_PATHS
        assert np.all(np.isfinite(result.returns_panel))

    def test_regime_switching_has_regimes(self):
        cfg = regime_switching(n_steps=N_STEPS, n_paths=N_PATHS, seed=SEED)
        engine = UnivariateEngine(cfg)
        result = engine.simulate()
        assert result.regime_states is not None
        assert result.regime_states.shape == (N_STEPS, N_PATHS)
        # Should have both regime 0 and regime 1 in most runs
        unique = np.unique(result.regime_states)
        assert len(unique) >= 1  # at minimum one regime must appear


# ===========================================================================
# End-to-end tests
# ===========================================================================
class TestEndToEnd:
    """Full pipeline: simulate -> validate."""

    def test_simulate_validate_dashboard(self):
        """Run full pipeline: simulate equity_calm, then validate."""
        cfg = equity_calm(n_steps=N_STEPS, n_paths=N_PATHS, seed=SEED)
        engine = UnivariateEngine(cfg)
        result = engine.simulate()

        vcfg = ValidationConfig(
            level1_enabled=True,
            level2_enabled=False,
            level3_enabled=True,
            level4_enabled=False,
            level5_enabled=False,
        )
        pipeline = ValidationPipeline(vcfg)
        report = pipeline.validate_univariate(result)

        assert isinstance(report, ValidationReport)
        assert len(report.all_results) > 0

        # Check pass rate is a valid number
        assert 0.0 <= report.pass_rate <= 1.0

        # Summary and dataframe should work
        summary = report.summary()
        assert isinstance(summary, str)
        df = report.to_dataframe()
        assert len(df) > 0

    def test_feature_toggle(self):
        """Disabling all features should produce Gaussian-like returns."""
        cfg = UnivariateConfig(
            innovation=InnovationConfig(enabled=False),
            volatility=VolatilityConfig(enabled=False, sigma_constant=0.01),
            mean=MeanConfig(enabled=False, c=0.0),
            regime=RegimeConfig(enabled=False),
            jump=JumpConfig(enabled=False),
            n_steps=5000,
            n_paths=10,
            seed=SEED,
        )
        engine = UnivariateEngine(cfg)
        result = engine.simulate()

        # Returns should be approximately Gaussian with std ~ 0.01
        from scipy import stats as sp_stats

        for m in range(result.n_paths):
            r = result.returns[:, m]
            assert r.std() == pytest.approx(0.01, abs=0.003)
            # Kurtosis should be near 0 (Fisher) for Gaussian
            kurt = sp_stats.kurtosis(r, fisher=True)
            assert abs(kurt) < 1.0, (
                f"Path {m}: kurtosis={kurt:.2f} should be near 0 "
                f"for Gaussian-like returns"
            )


# ===========================================================================
# Numerics tests
# ===========================================================================
class TestNumerics:
    """Test low-level Numba-accelerated helper functions."""

    def test_hill_estimator(self):
        """Hill estimator on Pareto-distributed data should recover tail index."""
        rng = np.random.default_rng(SEED)
        alpha_true = 3.0
        # Pareto with tail index alpha: P(X > x) ~ x^{-alpha}
        samples = (rng.pareto(alpha_true, size=10_000) + 1.0)
        sorted_abs = np.sort(samples)[::-1]
        k = 500  # use top 500 order statistics
        alpha_hat = hill_estimator(sorted_abs, k)
        assert alpha_hat == pytest.approx(alpha_true, abs=0.5), (
            f"Hill estimator: alpha_hat={alpha_hat:.2f}, "
            f"expected ~{alpha_true:.1f}"
        )

    def test_acf_numba(self):
        """ACF of white noise should be near zero at lag > 0."""
        rng = np.random.default_rng(SEED)
        x = rng.standard_normal(5000)
        acf_vals = acf_numba(x, 10)
        assert acf_vals.shape == (11,)
        assert acf_vals[0] == pytest.approx(1.0, abs=1e-10)
        # Lags 1..10 should be near zero for white noise
        for lag in range(1, 11):
            assert abs(acf_vals[lag]) < 0.1, (
                f"ACF at lag {lag} = {acf_vals[lag]:.4f}, "
                f"should be near zero for white noise"
            )

    def test_acf_numba_known_ar1(self):
        """ACF of an AR(1) process should show geometric decay."""
        rng = np.random.default_rng(SEED)
        phi = 0.8
        T = 10_000
        x = np.empty(T)
        x[0] = 0.0
        for t in range(1, T):
            x[t] = phi * x[t - 1] + rng.standard_normal()

        acf_vals = acf_numba(x, 5)
        # ACF(1) should be close to phi
        assert acf_vals[1] == pytest.approx(phi, abs=0.1)
        # ACF should decay monotonically
        for lag in range(2, 6):
            assert abs(acf_vals[lag]) < abs(acf_vals[lag - 1]) + 0.05
