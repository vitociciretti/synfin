"""Canned calibrations for common market regimes.

Each preset returns a fully-configured ``UnivariateConfig`` or
``PortfolioConfig`` ready for simulation.
"""

from __future__ import annotations

import warnings

import numpy as np

from synfin.config import (
    CopulaConfig,
    CorrelationShockConfig,
    InnovationConfig,
    JumpConfig,
    MeanConfig,
    PortfolioConfig,
    RegimeConfig,
    UnivariateConfig,
    ValidationConfig,
    VolatilityConfig,
)
from synfin.multivariate.correlation import CorrelationMatrix
from synfin.types import CopulaType, InnovationType, VolatilityType


# ── Helpers ───────────────────────────────────────────────────────────────

def _sanitize_corr(R: np.ndarray) -> np.ndarray:
    """Validate and repair a correlation matrix if necessary."""
    report = CorrelationMatrix.validate_correlation_matrix(R)
    if not report["positive_semidefinite"] or not report["unit_diagonal"]:
        warnings.warn(
            "Correlation matrix is not valid PSD with unit diagonal — "
            "projecting to nearest valid correlation matrix.",
            stacklevel=3,
        )
        R = CorrelationMatrix.nearest_psd(R)
    return R


# ── Univariate presets ────────────────────────────────────────────────────

def gaussian_baseline(
    n_steps: int = 2520, n_paths: int = 1000, seed: int | None = 42,
) -> UnivariateConfig:
    """Pure Gaussian random walk — null model for validation testing.

    Everything is disabled: N(0,1) innovations, constant vol, no GARCH,
    no jumps, no regimes, no AR.
    """
    return UnivariateConfig(
        innovation=InnovationConfig(enabled=False),
        volatility=VolatilityConfig(
            enabled=False, sigma_constant=0.01,
        ),
        mean=MeanConfig(enabled=False, c=0.0002),
        regime=RegimeConfig(enabled=False),
        jump=JumpConfig(enabled=False),
        n_steps=n_steps,
        n_paths=n_paths,
        seed=seed,
    )


def equity_calm(
    n_steps: int = 2520, n_paths: int = 1000, seed: int | None = 42,
) -> UnivariateConfig:
    """Typical calm-market equity: mild fat tails, moderate vol clustering.

    Calibrated to resemble S&P 500 returns in a low-VIX environment.
    """
    return UnivariateConfig(
        innovation=InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
            nu=7.0,       # moderate fat tails
            lam=-0.08,    # slight negative skew
        ),
        volatility=VolatilityConfig(
            enabled=True,
            model=VolatilityType.GJR_GARCH,
            omega=2e-6,
            alpha=0.04,
            beta=0.93,
            gamma=0.03,
            sigma_constant=0.008,
        ),
        mean=MeanConfig(enabled=False, c=0.0003),
        regime=RegimeConfig(enabled=False),
        jump=JumpConfig(enabled=False),
        n_steps=n_steps,
        n_paths=n_paths,
        seed=seed,
    )


def equity_crisis(
    n_steps: int = 2520, n_paths: int = 1000, seed: int | None = 42,
) -> UnivariateConfig:
    """Stressed equity: heavy tails, strong leverage, jumps.

    Calibrated to capture 2008-type stress dynamics.
    Drift targets ~3% annualized return (lower than calm due to crisis dynamics),
    with partial compensation for jump drag (lambda*mu_j).
    """
    return UnivariateConfig(
        innovation=InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
            nu=4.5,       # heavy tails
            lam=-0.15,    # strong negative skew
        ),
        volatility=VolatilityConfig(
            enabled=True,
            model=VolatilityType.GJR_GARCH,
            omega=5e-6,
            alpha=0.08,
            beta=0.85,
            gamma=0.07,
            sigma_constant=0.012,  # ≈ unconditional vol sqrt(omega/(1-persistence))
        ),
        mean=MeanConfig(enabled=False, c=0.0003),
        regime=RegimeConfig(enabled=False),
        jump=JumpConfig(
            enabled=True,
            lambda_j=0.01,    # ~2.5 jumps/year (was 0.02)
            mu_j=-0.02,       # -2% mean jump (was -0.03)
            sigma_j=0.03,     # 3% jump vol (was 0.04)
        ),
        n_steps=n_steps,
        n_paths=n_paths,
        seed=seed,
    )


def regime_switching(
    n_steps: int = 2520, n_paths: int = 1000, seed: int | None = 42,
) -> UnivariateConfig:
    """Two-regime model: calm (95% persistence) and stressed (90%).

    Regime 0 = calm (low vol), Regime 1 = stressed (high vol + jumps).
    Drift targets ~5% annualized return (blended across regimes),
    with compensation for jump drag (lambda*mu_j).
    """
    trans = np.array([
        [0.98, 0.02],
        [0.05, 0.95],
    ])
    return UnivariateConfig(
        innovation=InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
            nu=6.0,
            lam=-0.10,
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
        mean=MeanConfig(enabled=False, c=0.0006),
        regime=RegimeConfig(
            enabled=True,
            n_regimes=2,
            transition_matrix=trans,
            regime_volatility=(
                VolatilityConfig(  # calm: uncond vol ≈ sqrt(1e-6/0.02) ≈ 0.007
                    enabled=True, omega=1e-6,
                    alpha=0.03, beta=0.94, gamma=0.02,
                    sigma_constant=0.007,
                ),
                VolatilityConfig(  # stressed: uncond vol ≈ sqrt(8e-6/0.06) ≈ 0.0115
                    enabled=True, omega=8e-6,
                    alpha=0.10, beta=0.80, gamma=0.08,
                    sigma_constant=0.0115,
                ),
            ),
        ),
        jump=JumpConfig(
            enabled=True,
            lambda_j=0.02,    # ~5 jumps/year (was 0.03)
            mu_j=-0.02,       # -2% mean jump (was -0.025)
            sigma_j=0.03,     # 3% jump vol (was 0.035)
        ),
        n_steps=n_steps,
        n_paths=n_paths,
        seed=seed,
    )


# ── Multivariate presets ─────────────────────────────────────────────────

def multi_asset(
    n_assets: int = 5,
    n_steps: int = 2520,
    n_paths: int = 500,
    seed: int | None = 42,
) -> PortfolioConfig:
    """Multi-asset portfolio with Student-t copula and mild correlation.

    Creates ``n_assets`` equities with slightly different calibrations
    and a block-diagonal correlation matrix.
    """
    names = tuple(f"Asset_{i+1}" for i in range(n_assets))

    # Vary parameters slightly across assets
    configs = []
    base_nus = np.linspace(5.0, 8.0, n_assets)
    base_lams = np.linspace(-0.15, -0.05, n_assets)
    for i in range(n_assets):
        configs.append(UnivariateConfig(
            innovation=InnovationConfig(
                enabled=True,
                distribution=InnovationType.SKEWED_T,
                nu=float(base_nus[i]),
                lam=float(base_lams[i]),
            ),
            volatility=VolatilityConfig(
                enabled=True,
                omega=2e-6,
                alpha=0.05,
                beta=0.90,
                gamma=0.04,
                sigma_constant=0.01,
            ),
            mean=MeanConfig(enabled=False, c=0.0002),
            regime=RegimeConfig(enabled=False),
            jump=JumpConfig(enabled=False),
            n_steps=n_steps,
            n_paths=n_paths,
            seed=None,  # seed controlled at portfolio level
        ))

    # Equicorrelation with rho = 0.4
    rho = 0.4
    corr = np.full((n_assets, n_assets), rho)
    np.fill_diagonal(corr, 1.0)
    corr = _sanitize_corr(corr)

    return PortfolioConfig(
        asset_names=names,
        asset_configs=tuple(configs),
        correlation_matrix=corr,
        copula=CopulaConfig(
            enabled=True,
            copula_type=CopulaType.STUDENT_T,
            dof=6.0,
        ),
        correlation_shock=CorrelationShockConfig(enabled=False),
        n_steps=n_steps,
        n_paths=n_paths,
        seed=seed,
    )


def stressed_portfolio(
    n_assets: int = 5,
    n_steps: int = 2520,
    n_paths: int = 500,
    seed: int | None = 42,
) -> PortfolioConfig:
    """Stressed multi-asset: correlation shock + heavy tails + common jumps.

    Drift targets ~3% annualized return (lower than calm due to stress dynamics).
    """
    base = multi_asset(n_assets, n_steps, n_paths, seed)

    # Override with stressed asset configs
    stressed_configs = []
    for cfg in base.asset_configs:
        stressed_configs.append(UnivariateConfig(
            innovation=InnovationConfig(
                enabled=True,
                distribution=InnovationType.SKEWED_T,
                nu=4.5,
                lam=-0.15,
            ),
            volatility=VolatilityConfig(
                enabled=True,
                omega=5e-6,
                alpha=0.08,
                beta=0.85,
                gamma=0.06,
                sigma_constant=0.012,
            ),
            mean=MeanConfig(enabled=False, c=0.0003),
            regime=cfg.regime,
            jump=JumpConfig(
                enabled=True,
                lambda_j=0.01,
                mu_j=-0.02,
                sigma_j=0.03,
            ),
            n_steps=n_steps,
            n_paths=n_paths,
        ))

    # Higher correlation for stress
    rho = 0.6
    corr = np.full((n_assets, n_assets), rho)
    np.fill_diagonal(corr, 1.0)
    corr = _sanitize_corr(corr)

    return PortfolioConfig(
        asset_names=base.asset_names,
        asset_configs=tuple(stressed_configs),
        correlation_matrix=corr,
        copula=CopulaConfig(
            enabled=True,
            copula_type=CopulaType.STUDENT_T,
            dof=4.0,
        ),
        correlation_shock=CorrelationShockConfig(
            enabled=True,
            shock_magnitude=0.5,
            target_eigenvalues="signal",
        ),
        n_steps=n_steps,
        n_paths=n_paths,
        seed=seed,
    )


# ── Validation preset ────────────────────────────────────────────────────

def default_validation() -> ValidationConfig:
    """Default validation config: levels 1-3 enabled, 4-5 disabled."""
    return ValidationConfig(
        level1_enabled=True,
        level2_enabled=True,
        level3_enabled=True,
        level4_enabled=False,
        level5_enabled=False,
        significance_level=0.05,
    )


def full_validation() -> ValidationConfig:
    """All five validation levels enabled."""
    return ValidationConfig(
        level1_enabled=True,
        level2_enabled=True,
        level3_enabled=True,
        level4_enabled=True,
        level5_enabled=True,
        significance_level=0.05,
        n_bootstrap=500,
        n_calibration_epochs=5,
        n_strategy_trials=50,
    )
