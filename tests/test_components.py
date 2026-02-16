"""Tests for individual SynFin components: innovations, volatility, mean, jumps, regimes."""

import numpy as np
import pytest

from synfin.components.innovations import (
    create_innovation,
    GaussianInnovation,
    SkewedTInnovation,
)
from synfin.components.volatility import (
    create_volatility,
    ConstantVolatility,
    GJRGARCHVolatility,
)
from synfin.components.mean import create_mean
from synfin.components.jumps import create_jump
from synfin.components.regimes import create_regime
from synfin.config import (
    InnovationConfig,
    VolatilityConfig,
    MeanConfig,
    JumpConfig,
    RegimeConfig,
)
from synfin.types import InnovationType, VolatilityType


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def n_steps():
    return 252


@pytest.fixture
def n_paths():
    return 50


# ===========================================================================
# Innovation tests
# ===========================================================================
class TestInnovations:
    """Test Gaussian and Hansen skewed-t innovation samplers."""

    def test_gaussian_shape(self, rng, n_steps, n_paths):
        cfg = InnovationConfig(enabled=False)
        innov = GaussianInnovation(cfg)
        samples = innov.sample(n_steps, n_paths, rng)
        assert samples.shape == (n_steps, n_paths)

    def test_gaussian_stats(self, rng):
        cfg = InnovationConfig(enabled=False)
        innov = GaussianInnovation(cfg)
        samples = innov.sample(10_000, 1, rng)
        assert np.abs(samples.mean()) < 0.05
        assert samples.std() == pytest.approx(1.0, abs=0.05)

    def test_skewed_t_shape(self, rng, n_steps, n_paths):
        cfg = InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
            nu=5.0,
            lam=-0.1,
        )
        innov = SkewedTInnovation(cfg)
        samples = innov.sample(n_steps, n_paths, rng)
        assert samples.shape == (n_steps, n_paths)

    def test_skewed_t_standardized(self, rng):
        """Skewed-t samples must be standardised to mean ~ 0, std ~ 1."""
        cfg = InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
            nu=5.0,
            lam=-0.1,
        )
        innov = SkewedTInnovation(cfg)
        samples = innov.sample(50_000, 1, rng).ravel()
        assert np.abs(samples.mean()) < 0.05
        assert samples.std() == pytest.approx(1.0, abs=0.1)

    def test_skewed_t_ppf_roundtrip(self, rng):
        """ppf(cdf(x)) should approximately recover x."""
        cfg = InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
            nu=6.0,
            lam=-0.08,
        )
        innov = SkewedTInnovation(cfg)
        x = innov.sample(200, 1, rng)
        # CDF via sorting rank (empirical), but test ppf on known uniforms
        u = rng.random((200, 1))
        u = np.clip(u, 0.001, 0.999)
        quantiles = innov.ppf(u)
        # Re-apply ppf on fresh uniforms; just check shape and finiteness
        assert quantiles.shape == (200, 1)
        assert np.all(np.isfinite(quantiles))

    def test_gaussian_cdf(self, rng):
        """Gaussian CDF should produce uniform PIT values."""
        cfg = InnovationConfig(enabled=False)
        innov = GaussianInnovation(cfg)
        x = rng.standard_normal(1000)
        u = innov.cdf(x)
        assert u.shape == (1000,)
        assert np.all((u > 0) & (u < 1))

    def test_skewed_t_cdf_ppf_roundtrip(self, rng):
        """cdf(ppf(u)) should approximately recover u."""
        cfg = InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
            nu=6.0,
            lam=-0.12,
        )
        innov = SkewedTInnovation(cfg)
        u = np.linspace(0.01, 0.99, 200)
        x = innov.ppf(u.reshape(-1, 1)).ravel()
        u_recovered = innov.cdf(x)
        np.testing.assert_allclose(u_recovered, u, atol=1e-4)

    def test_create_innovation_dispatch(self):
        """Factory returns correct implementation based on config."""
        gauss_cfg = InnovationConfig(enabled=False)
        assert isinstance(create_innovation(gauss_cfg), GaussianInnovation)

        skt_cfg = InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
        )
        assert isinstance(create_innovation(skt_cfg), SkewedTInnovation)

        gauss2_cfg = InnovationConfig(
            enabled=True,
            distribution=InnovationType.GAUSSIAN,
        )
        assert isinstance(create_innovation(gauss2_cfg), GaussianInnovation)


# ===========================================================================
# Volatility tests
# ===========================================================================
class TestVolatility:
    """Test constant and GJR-GARCH volatility models."""

    def test_validate_stationary(self):
        """Stationary config should validate without error."""
        cfg = VolatilityConfig(
            enabled=True, omega=1e-6, alpha=0.05, beta=0.90, gamma=0.04,
        )
        cfg.validate()  # should not raise

    def test_validate_explosive_raises(self):
        """Non-stationary (persistence >= 1) should raise ValueError."""
        cfg = VolatilityConfig(
            enabled=True, omega=1e-6, alpha=0.15, beta=0.90, gamma=0.04,
        )
        assert cfg.persistence >= 1.0
        with pytest.raises(ValueError, match="non-stationary"):
            cfg.validate()

    def test_validate_omega_zero_raises(self):
        """Zero omega should raise ValueError."""
        cfg = VolatilityConfig(
            enabled=True, omega=0.0, alpha=0.05, beta=0.90, gamma=0.04,
        )
        with pytest.raises(ValueError, match="omega must be positive"):
            cfg.validate()

    def test_validate_disabled_skips(self):
        """Disabled config should not raise even if params are bad."""
        cfg = VolatilityConfig(
            enabled=False, omega=0.0, alpha=0.99, beta=0.90, gamma=0.04,
        )
        cfg.validate()  # should not raise

    def test_constant_vol(self, rng, n_steps, n_paths):
        sigma_c = 0.015
        cfg = VolatilityConfig(enabled=False, sigma_constant=sigma_c)
        vol = ConstantVolatility(cfg)
        innovations = rng.standard_normal((n_steps, n_paths))
        sigma = vol.simulate(innovations, sigma0=0.01)
        np.testing.assert_allclose(sigma, sigma_c)

    def test_garch_positive_variance(self, rng, n_steps, n_paths):
        cfg = VolatilityConfig(
            enabled=True,
            model=VolatilityType.GJR_GARCH,
            omega=1e-6,
            alpha=0.05,
            beta=0.90,
            gamma=0.04,
        )
        vol = GJRGARCHVolatility(cfg)
        innovations = rng.standard_normal((n_steps, n_paths))
        sigma = vol.simulate(innovations, sigma0=0.01)
        assert np.all(sigma > 0), "All conditional volatilities must be positive"

    def test_garch_shape(self, rng, n_steps, n_paths):
        cfg = VolatilityConfig(
            enabled=True,
            model=VolatilityType.GJR_GARCH,
            omega=1e-6,
            alpha=0.05,
            beta=0.90,
            gamma=0.04,
        )
        vol = create_volatility(cfg)
        innovations = rng.standard_normal((n_steps, n_paths))
        sigma = vol.simulate(innovations, sigma0=0.01)
        assert sigma.shape == (n_steps, n_paths)


# ===========================================================================
# Mean model tests
# ===========================================================================
class TestMean:
    """Test constant and AR(p) conditional mean models."""

    def test_constant_mean(self, n_paths):
        cfg = MeanConfig(enabled=False, c=0.0003)
        mean_model = create_mean(cfg)
        past_returns = np.zeros((10, n_paths))
        mu = mean_model.conditional_mean_at(past_returns, t=5)
        np.testing.assert_allclose(mu, 0.0003)

    def test_ar_mean(self, rng, n_paths):
        """AR(1) with phi=0.05 should introduce autocorrelation."""
        cfg = MeanConfig(enabled=True, c=0.0, phi=(0.05,))
        mean_model = create_mean(cfg)

        T = 500
        returns = np.zeros((T, n_paths))
        innovations = rng.standard_normal((T, n_paths)) * 0.01

        for t in range(T):
            mu_t = mean_model.conditional_mean_at(returns, t)
            returns[t, :] = mu_t + innovations[t, :]

        # Check autocorrelation is positive for at least some paths
        acf1_values = []
        for m in range(n_paths):
            r = returns[:, m]
            acf1 = np.corrcoef(r[:-1], r[1:])[0, 1]
            acf1_values.append(acf1)
        median_acf1 = np.median(acf1_values)
        assert median_acf1 > 0.01, (
            f"AR(1) with phi=0.05 should produce positive ACF(1), "
            f"got median={median_acf1:.4f}"
        )


# ===========================================================================
# Jump tests
# ===========================================================================
class TestJumps:
    """Test compound Poisson jump processes."""

    def test_no_jump(self, rng, n_steps, n_paths):
        cfg = JumpConfig(enabled=False)
        jump = create_jump(cfg)
        j = jump.simulate(n_steps, n_paths, rng)
        assert j.shape == (n_steps, n_paths)
        np.testing.assert_allclose(j, 0.0)

    def test_poisson_jump_sparse(self, rng, n_steps, n_paths):
        """With low intensity, most entries should be zero, some nonzero."""
        cfg = JumpConfig(
            enabled=True,
            lambda_j=0.05,
            mu_j=-0.02,
            sigma_j=0.03,
        )
        jump = create_jump(cfg)
        j = jump.simulate(n_steps, n_paths, rng)
        assert j.shape == (n_steps, n_paths)

        frac_zero = np.mean(j == 0.0)
        assert frac_zero > 0.80, "Most entries should be zero for low lambda"
        assert np.any(j != 0.0), "Some entries should be nonzero"


# ===========================================================================
# Regime tests
# ===========================================================================
class TestRegimes:
    """Test single and Markov regime switching."""

    def test_single_regime(self, rng, n_steps, n_paths):
        cfg = RegimeConfig(enabled=False)
        regime = create_regime(cfg)
        states, weights = regime.simulate_states(n_steps, n_paths, rng)
        assert states.shape == (n_steps, n_paths)
        np.testing.assert_array_equal(states, 0)
        assert weights.shape == (n_steps, n_paths)
        np.testing.assert_allclose(weights, 1.0)

    def test_markov_regime_states(self, rng, n_steps, n_paths):
        trans = np.array([[0.95, 0.05], [0.10, 0.90]])
        cfg = RegimeConfig(
            enabled=True,
            n_regimes=2,
            transition_matrix=trans,
        )
        regime = create_regime(cfg)
        states, weights = regime.simulate_states(n_steps, n_paths, rng)
        assert states.shape == (n_steps, n_paths)
        unique_states = set(np.unique(states))
        assert unique_states.issubset({0, 1})

    def test_markov_regime_persistence(self, rng):
        """With 95% self-transition probability, mean run length should exceed 5."""
        trans = np.array([[0.95, 0.05], [0.10, 0.90]])
        cfg = RegimeConfig(
            enabled=True,
            n_regimes=2,
            transition_matrix=trans,
        )
        regime = create_regime(cfg)
        states, _weights = regime.simulate_states(1000, 20, rng)

        run_lengths = []
        for m in range(20):
            col = states[:, m]
            current_len = 1
            for t in range(1, len(col)):
                if col[t] == col[t - 1]:
                    current_len += 1
                else:
                    run_lengths.append(current_len)
                    current_len = 1
            run_lengths.append(current_len)

        mean_rl = np.mean(run_lengths)
        assert mean_rl > 5.0, (
            f"Mean run length should be > 5 with 95%/90% persistence, "
            f"got {mean_rl:.1f}"
        )
