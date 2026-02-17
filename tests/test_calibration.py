"""Tests for the SynFin calibration module: round-trip simulate -> calibrate -> compare."""

import numpy as np
import pytest

from synfin import UnivariateEngine, PortfolioEngine
from synfin.config import InnovationConfig, PortfolioConfig, UnivariateConfig, VolatilityConfig
from synfin.presets import equity_calm, equity_crisis, multi_asset, regime_switching
from synfin.types import InnovationType
from synfin.components.innovations import SkewedTInnovation
from synfin.calibration.mean import calibrate_mean
from synfin.calibration.garch import calibrate_garch
from synfin.calibration.innovation import calibrate_innovation
from synfin.calibration.jumps import calibrate_jumps
from synfin.calibration import Calibrator
from synfin.calibration.regime import calibrate_regime


# ===========================================================================
# Mean calibration
# ===========================================================================
class TestMeanCalibration:
    def test_ar1_recovery(self):
        """Fit AR(1) on synthetic AR(1) data and recover the coefficient."""
        rng = np.random.default_rng(42)
        T = 5000
        r = np.empty(T)
        r[0] = 0.0
        phi_true = 0.05
        c_true = 0.0001
        for t in range(1, T):
            r[t] = c_true + phi_true * r[t - 1] + rng.normal(0, 0.01)

        mean_cfg = calibrate_mean(r, max_p=5)
        assert mean_cfg.enabled is True
        assert mean_cfg.p >= 1
        assert mean_cfg.phi[0] == pytest.approx(phi_true, abs=0.03)

    def test_no_ar_returns_disabled(self):
        """Pure noise should select p=0 (disabled mean)."""
        rng = np.random.default_rng(42)
        r = rng.normal(0, 0.01, size=2000)
        mean_cfg = calibrate_mean(r, max_p=5)
        # BIC should prefer p=0 for white noise
        assert mean_cfg.p == 0


# ===========================================================================
# GARCH calibration
# ===========================================================================
class TestGARCHCalibration:
    def test_garch_recovery(self):
        """Fit GARCH on simulated equity_calm data and check parameter proximity."""
        cfg = equity_calm(n_steps=5000, n_paths=1, seed=42)
        engine = UnivariateEngine(cfg)
        result = engine.simulate()
        returns = result.returns[:, 0]

        garch_result = calibrate_garch(returns)

        # Tightened tolerances: alpha within 0.04, beta within 0.08
        assert garch_result.config.alpha == pytest.approx(cfg.volatility.alpha, abs=0.04)
        assert garch_result.config.beta == pytest.approx(cfg.volatility.beta, abs=0.08)
        assert garch_result.converged is True
        assert garch_result.standardized_residuals.shape == returns.shape
        assert garch_result.log_likelihood > -np.inf
        assert garch_result.aic < np.inf

    def test_garch_stationarity(self):
        """Fitted GARCH should be stationary."""
        rng = np.random.default_rng(42)
        returns = rng.normal(0, 0.01, size=2000)
        garch_result = calibrate_garch(returns)
        persistence = (
            garch_result.config.alpha
            + garch_result.config.beta
            + garch_result.config.gamma / 2
        )
        assert persistence < 1.0

    def test_garch_multistart_improves(self):
        """Multi-start should find equal or better LL than single-start."""
        cfg = equity_calm(n_steps=3000, n_paths=1, seed=99)
        engine = UnivariateEngine(cfg)
        returns = engine.simulate().returns[:, 0]

        # Single start
        single = calibrate_garch(returns, initial_params=(1e-6, 0.05, 0.90, 0.03))
        # Multi-start (default)
        multi = calibrate_garch(returns)

        # Multi-start should achieve at least as good a log-likelihood
        assert multi.log_likelihood >= single.log_likelihood - 1.0

    def test_garch_conditional_variance_positive(self):
        """Conditional variance should always be positive."""
        cfg = equity_calm(n_steps=3000, n_paths=1, seed=7)
        engine = UnivariateEngine(cfg)
        returns = engine.simulate().returns[:, 0]
        garch_result = calibrate_garch(returns)
        assert np.all(garch_result.conditional_variance > 0)

    def test_garch_param_std_errors(self):
        """Hessian-based standard errors should be populated and reasonable."""
        cfg = equity_calm(n_steps=5000, n_paths=1, seed=42)
        engine = UnivariateEngine(cfg)
        returns = engine.simulate().returns[:, 0]

        garch_result = calibrate_garch(returns)
        se = garch_result.param_std_errors

        # All four parameters should have standard errors
        assert "omega" in se
        assert "alpha" in se
        assert "beta" in se
        assert "gamma" in se

        # Standard errors should be finite and positive (well-identified model)
        for name, val in se.items():
            assert np.isfinite(val), f"{name} SE is not finite"
            assert val > 0, f"{name} SE should be positive"

        # SE for alpha should be small relative to alpha itself
        assert se["alpha"] < garch_result.config.alpha + 0.05


# ===========================================================================
# Innovation calibration
# ===========================================================================
class TestInnovationCalibration:
    def test_skewed_t_recovery(self):
        """Fit skewed-t on known standardized residuals."""
        cfg = InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
            nu=5.0,
            lam=-0.1,
        )
        innov = SkewedTInnovation(cfg)
        rng = np.random.default_rng(42)
        z = innov.sample(5000, 1, rng).ravel()

        innov_cfg = calibrate_innovation(z)
        assert innov_cfg.distribution == InnovationType.SKEWED_T
        # Tightened: nu within 1.5, lam within 0.12
        assert innov_cfg.nu == pytest.approx(5.0, abs=1.5)
        assert innov_cfg.lam == pytest.approx(-0.1, abs=0.12)

    def test_gaussian_prefers_gaussian(self):
        """For truly Gaussian data, AIC should prefer Gaussian."""
        rng = np.random.default_rng(42)
        z = rng.standard_normal(5000)
        innov_cfg = calibrate_innovation(z)
        # Either Gaussian or skewed-t with high nu (near Gaussian)
        if innov_cfg.distribution == InnovationType.SKEWED_T:
            assert innov_cfg.nu > 15  # high dof ~ Gaussian

    def test_heavy_tail_detection(self):
        """Student-t with nu=3 should be detected as clearly skewed-t."""
        rng = np.random.default_rng(42)
        cfg = InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
            nu=3.5,
            lam=-0.2,
        )
        innov = SkewedTInnovation(cfg)
        z = innov.sample(8000, 1, rng).ravel()

        innov_cfg = calibrate_innovation(z)
        assert innov_cfg.distribution == InnovationType.SKEWED_T
        assert innov_cfg.nu < 8.0  # should detect heavy tails


# ===========================================================================
# Jump calibration
# ===========================================================================
class TestJumpCalibration:
    def test_jump_detection(self):
        """Detect injected jumps in a return series."""
        rng = np.random.default_rng(42)
        T = 5000
        z = rng.standard_normal(T)
        sigma = np.full(T, 0.01)

        # Inject 20 jumps at known positions
        jump_idx = rng.choice(T, size=20, replace=False)
        z[jump_idx] += rng.choice([-1, 1], size=20) * 4.0  # above threshold

        jump_cfg = calibrate_jumps(z, sigma, threshold=3.0)
        assert jump_cfg.enabled is True
        assert jump_cfg.lambda_j > 0
        # Intensity should be close to 20/5000 = 0.004
        assert jump_cfg.lambda_j == pytest.approx(20 / 5000, abs=0.005)

    def test_no_jumps_returns_disabled(self):
        """Clean data should produce disabled jump config."""
        rng = np.random.default_rng(42)
        z = rng.standard_normal(2000)  # max |z| rarely exceeds 3
        sigma = np.full(2000, 0.01)
        jump_cfg = calibrate_jumps(z, sigma, threshold=4.0)
        # With threshold=4, very few (if any) detections
        assert jump_cfg.enabled is False or jump_cfg.lambda_j < 0.01

    def test_jump_uses_conditional_vol(self):
        """Jump sizes should scale with per-observation conditional volatility."""
        rng = np.random.default_rng(42)
        T = 5000
        z = rng.standard_normal(T)
        # Heterogeneous volatility: first half low, second half high
        sigma = np.concatenate([
            np.full(T // 2, 0.005),
            np.full(T - T // 2, 0.020),
        ])
        # Inject jumps only in the high-vol period
        jump_idx = np.arange(T // 2 + 10, T // 2 + 30)
        z[jump_idx] += 5.0

        jump_cfg = calibrate_jumps(z, sigma, threshold=3.0)
        assert jump_cfg.enabled is True
        # Jump sizes should reflect high-vol period (sigma~0.02), not mean
        assert abs(jump_cfg.mu_j) > 0.05  # 5 * 0.02 = 0.1 approx


# ===========================================================================
# Config convenience factory
# ===========================================================================
class TestConfigWithOverrides:
    def test_override_top_level(self):
        """with_overrides should change top-level fields."""
        cfg = equity_calm(n_steps=252, n_paths=100)
        new_cfg = cfg.with_overrides(n_paths=500, n_steps=504)
        assert new_cfg.n_paths == 500
        assert new_cfg.n_steps == 504
        # Other fields should be preserved
        assert new_cfg.volatility == cfg.volatility
        assert new_cfg.innovation == cfg.innovation

    def test_override_nested_dict(self):
        """with_overrides should merge dicts into nested frozen configs."""
        cfg = equity_calm()
        new_cfg = cfg.with_overrides(volatility={"alpha": 0.08, "beta": 0.88})
        assert new_cfg.volatility.alpha == 0.08
        assert new_cfg.volatility.beta == 0.88
        # Unchanged fields should be preserved
        assert new_cfg.volatility.omega == cfg.volatility.omega
        assert new_cfg.volatility.gamma == cfg.volatility.gamma

    def test_override_nested_config(self):
        """with_overrides should accept a full sub-config object."""
        cfg = equity_calm()
        new_vol = VolatilityConfig(enabled=True, omega=1e-5, alpha=0.1, beta=0.8, gamma=0.05)
        new_cfg = cfg.with_overrides(volatility=new_vol)
        assert new_cfg.volatility.alpha == 0.1
        assert new_cfg.volatility.omega == 1e-5

    def test_override_returns_new_instance(self):
        """with_overrides should not mutate the original."""
        cfg = equity_calm()
        new_cfg = cfg.with_overrides(n_paths=999)
        assert cfg.n_paths != 999
        assert new_cfg.n_paths == 999


# ===========================================================================
# Full calibrator integration
# ===========================================================================
class TestCalibratorIntegration:
    def test_full_univariate_calibration(self):
        """Full round-trip: simulate -> calibrate -> simulate with fitted params."""
        cfg = equity_calm(n_steps=2520, n_paths=1, seed=42)
        engine = UnivariateEngine(cfg)
        result = engine.simulate()
        returns = result.returns[:, 0]

        calibrator = Calibrator(returns)
        cal_result = calibrator.fit_univariate()

        # Config should be valid
        assert cal_result.config is not None
        assert cal_result.standardized_residuals.shape == returns.shape

        # Simulate with calibrated config
        cal_engine = UnivariateEngine(cal_result.config)
        cal_sim = cal_engine.simulate()

        # Volatility should be in the same ballpark (tightened from rel=0.5 to rel=0.4)
        orig_vol = returns.std()
        cal_vol = cal_sim.returns[:, 0].std()
        assert cal_vol == pytest.approx(orig_vol, rel=0.4)

        # Diagnostics should be populated
        assert "garch_persistence" in cal_result.diagnostics
        assert cal_result.diagnostics["garch_persistence"] < 1.0

        # Hessian-based CIs should be in diagnostics
        assert "garch_param_std_errors" in cal_result.diagnostics
        se = cal_result.diagnostics["garch_param_std_errors"]
        assert "alpha" in se and "beta" in se

    def test_crisis_calibration_round_trip(self):
        """Round-trip on equity_crisis preset (heavier tails, jumps)."""
        cfg = equity_crisis(n_steps=5000, n_paths=1, seed=42)
        engine = UnivariateEngine(cfg)
        result = engine.simulate()
        returns = result.returns[:, 0]

        calibrator = Calibrator(returns)
        cal_result = calibrator.fit_univariate()

        # Should detect skewed-t (not Gaussian)
        assert cal_result.config.innovation.distribution == InnovationType.SKEWED_T
        # Persistence should be reasonable
        assert cal_result.diagnostics["garch_persistence"] < 1.0
        assert cal_result.diagnostics["garch_persistence"] > 0.5

    def test_standardized_residuals_near_unit(self):
        """Standardized residuals should have approximately unit variance."""
        cfg = equity_calm(n_steps=5000, n_paths=1, seed=42)
        engine = UnivariateEngine(cfg)
        returns = engine.simulate().returns[:, 0]

        calibrator = Calibrator(returns)
        cal_result = calibrator.fit_univariate()

        z = cal_result.standardized_residuals
        assert np.std(z) == pytest.approx(1.0, abs=0.15)
        assert abs(np.mean(z)) < 0.05


# ===========================================================================
# Regime calibration (Hamilton filter)
# ===========================================================================
class TestRegimeCalibration:
    def test_two_regime_detection(self):
        """Hamilton filter should detect two distinct volatility regimes."""
        rng = np.random.default_rng(42)
        T = 3000
        # Low-vol regime (sigma=0.005) for first half, high-vol (sigma=0.02) for second
        r = np.concatenate([
            rng.normal(0, 0.005, T // 2),
            rng.normal(0, 0.020, T - T // 2),
        ])
        result = calibrate_regime(r, n_regimes=2)

        assert result.config.enabled is True
        assert result.config.n_regimes == 2
        assert result.converged is True
        # Regime 0 should have lower vol than regime 1
        assert result.regime_volatilities[0] < result.regime_volatilities[1]
        # Volatilities should be in the right ballpark
        assert result.regime_volatilities[0] < 0.012
        assert result.regime_volatilities[1] > 0.012

    def test_smoothed_probabilities_valid(self):
        """Smoothed probabilities should sum to 1 at each time step."""
        rng = np.random.default_rng(42)
        r = rng.normal(0, 0.01, size=1000)
        result = calibrate_regime(r, n_regimes=2)

        probs = result.smoothed_probabilities
        assert probs.shape == (1000, 2)
        # Each row sums to ~1
        row_sums = probs.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=0.01)

    def test_transition_matrix_valid(self):
        """Fitted transition matrix should be row-stochastic."""
        rng = np.random.default_rng(42)
        r = rng.normal(0, 0.01, size=1000)
        result = calibrate_regime(r, n_regimes=2)

        P = result.config.transition_matrix
        assert P.shape == (2, 2)
        assert np.all(P >= 0)
        np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-6)

    def test_regime_switching_round_trip(self):
        """Calibrate regime model from regime_switching preset data."""
        cfg = regime_switching(n_steps=5000, n_paths=1, seed=42)
        engine = UnivariateEngine(cfg)
        returns = engine.simulate().returns[:, 0]

        result = calibrate_regime(returns, n_regimes=2)
        assert result.config.enabled is True
        # Should detect two regimes with different volatilities
        vol_ratio = result.regime_volatilities[1] / result.regime_volatilities[0]
        assert vol_ratio > 1.1  # high-vol regime should be noticeably higher


# ===========================================================================
# Portfolio calibration
# ===========================================================================
class TestPortfolioCalibration:
    def test_portfolio_calibration_basic(self):
        """Calibrator.fit_portfolio should return a valid PortfolioConfig."""
        # Simulate a small portfolio
        port_cfg = multi_asset(n_assets=3, n_steps=1000, n_paths=1, seed=42)
        engine = PortfolioEngine(port_cfg)
        port_result = engine.simulate()

        # Extract returns panel (T, N)
        panel = port_result.returns_panel[:, :, 0].T  # (N, T) -> need (T, N)
        # Actually returns_panel is (N, T, M), so:
        panel = port_result.returns_panel[:, :, 0]  # (N, T)
        panel = panel.T  # (T, N)

        result = Calibrator.fit_portfolio(panel)
        assert isinstance(result, PortfolioConfig)
        assert len(result.asset_configs) == 3
        assert result.correlation_matrix.shape == (3, 3)
        # Diagonal should be 1
        np.testing.assert_allclose(np.diag(result.correlation_matrix), 1.0, atol=1e-6)

    def test_portfolio_config_with_overrides(self):
        """PortfolioConfig.with_overrides() should work like UnivariateConfig."""
        cfg = multi_asset(n_assets=3)
        new_cfg = cfg.with_overrides(n_paths=50, n_steps=504)
        assert new_cfg.n_paths == 50
        assert new_cfg.n_steps == 504
        # Nested dict override
        new_cfg2 = cfg.with_overrides(copula={"dof": 4.0})
        assert new_cfg2.copula.dof == 4.0
        assert new_cfg2.copula.copula_type == cfg.copula.copula_type
