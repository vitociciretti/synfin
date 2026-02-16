"""SynFin Full Demo — all features, multi-asset, validation, dashboards.

Run:
    python examples/full_demo.py
"""

from __future__ import annotations

import numpy as np

from synfin import (
    InnovationConfig,
    JumpConfig,
    MeanConfig,
    PortfolioConfig,
    RegimeConfig,
    UnivariateConfig,
    UnivariateEngine,
    ValidationConfig,
    VolatilityConfig,
)
from synfin.presets import (
    equity_calm,
    equity_crisis,
    gaussian_baseline,
    multi_asset,
    regime_switching,
    stressed_portfolio,
)
from synfin.visualization.dashboard import Dashboard


def demo_univariate():
    """Demonstrate single-asset simulation with different presets."""
    print("=" * 60)
    print("UNIVARIATE DEMONSTRATIONS")
    print("=" * 60)

    presets = {
        "Gaussian baseline": gaussian_baseline(seed=42),
        "Equity (calm)": equity_calm(seed=42),
        "Equity (crisis)": equity_crisis(seed=42),
        "Regime switching": regime_switching(seed=42),
    }

    for name, config in presets.items():
        print(f"\n--- {name} ---")
        engine = UnivariateEngine(config)
        result = engine.simulate()

        r = result.returns
        print(f"  Steps={result.n_steps}, Paths={result.n_paths}")
        print(f"  Mean daily return  : {r.mean():.6f}")
        print(f"  Daily vol (median) : {np.std(r, axis=0).mean():.6f}")
        print(f"  Median final price : {result.prices[-1].mean():.2f}")
        print(f"  Median max DD      : {result.max_drawdown().mean():.3%}")
        print(f"  Median Sharpe      : {result.sharpe_ratio().mean():.3f}")

        if name == "Equity (calm)":
            calm_result = result

    return calm_result


def demo_custom_config():
    """Demonstrate building a fully custom configuration."""
    print("\n" + "=" * 60)
    print("CUSTOM CONFIGURATION")
    print("=" * 60)

    config = UnivariateConfig(
        innovation=InnovationConfig(
            enabled=True, nu=5.5, lam=-0.12,
        ),
        volatility=VolatilityConfig(
            enabled=True, omega=3e-6,
            alpha=0.06, beta=0.88, gamma=0.05,
            sigma_constant=0.012,
        ),
        mean=MeanConfig(
            enabled=True, c=0.0001, phi=(0.02, -0.01),
        ),
        jump=JumpConfig(
            enabled=True, lambda_j=0.03,
            mu_j=-0.02, sigma_j=0.03,
        ),
        regime=RegimeConfig(enabled=False),
        n_steps=504,   # ~2 years
        n_paths=200,
        seed=123,
    )

    engine = UnivariateEngine(config)
    result = engine.simulate()
    print(f"  Persistence : {config.volatility.persistence:.3f}")
    print(f"  LR variance : {config.volatility.unconditional_variance:.2e}")
    print(f"  Mean return  : {result.returns.mean():.6f}")
    print(f"  Vol (median) : {np.std(result.returns, axis=0).mean():.6f}")
    return result


def demo_feature_toggle():
    """Demonstrate toggling features on/off."""
    print("\n" + "=" * 60)
    print("FEATURE TOGGLE COMPARISON")
    print("=" * 60)

    from scipy.stats import kurtosis

    base = UnivariateConfig(
        innovation=InnovationConfig(enabled=False),
        volatility=VolatilityConfig(enabled=False, sigma_constant=0.01),
        mean=MeanConfig(enabled=False, c=0.0),
        jump=JumpConfig(enabled=False),
        n_steps=2520, n_paths=500, seed=42,
    )

    # Progressively enable features
    configs = {
        "Gaussian only": base,
        "+ Fat tails": UnivariateConfig(
            innovation=InnovationConfig(enabled=True, nu=5.0, lam=-0.1),
            volatility=base.volatility, mean=base.mean,
            jump=base.jump, n_steps=2520, n_paths=500, seed=42,
        ),
        "+ GARCH": UnivariateConfig(
            innovation=InnovationConfig(enabled=True, nu=5.0, lam=-0.1),
            volatility=VolatilityConfig(
                enabled=True, omega=2e-6, alpha=0.05,
                beta=0.90, gamma=0.04, sigma_constant=0.01,
            ),
            mean=base.mean, jump=base.jump,
            n_steps=2520, n_paths=500, seed=42,
        ),
        "+ Jumps": UnivariateConfig(
            innovation=InnovationConfig(enabled=True, nu=5.0, lam=-0.1),
            volatility=VolatilityConfig(
                enabled=True, omega=2e-6, alpha=0.05,
                beta=0.90, gamma=0.04, sigma_constant=0.01,
            ),
            mean=base.mean,
            jump=JumpConfig(
                enabled=True, lambda_j=0.03,
                mu_j=-0.02, sigma_j=0.03,
            ),
            n_steps=2520, n_paths=500, seed=42,
        ),
    }

    for name, cfg in configs.items():
        engine = UnivariateEngine(cfg)
        result = engine.simulate()
        r = result.returns[:, 0]
        k = kurtosis(r, fisher=True)
        print(f"  {name:20s} | kurt={k:6.2f} | vol={np.std(r):.5f}")


def demo_validation(result):
    """Demonstrate the validation pipeline."""
    print("\n" + "=" * 60)
    print("VALIDATION PIPELINE")
    print("=" * 60)

    try:
        from synfin.validation.report import ValidationPipeline
        from synfin.presets import default_validation

        pipeline = ValidationPipeline(default_validation())
        report = pipeline.validate_univariate(result)

        print(report.summary())
        return report
    except ImportError as e:
        print(f"  Validation not available: {e}")
        return None


def demo_multivariate():
    """Demonstrate multi-asset portfolio simulation."""
    print("\n" + "=" * 60)
    print("MULTI-ASSET PORTFOLIO")
    print("=" * 60)

    try:
        from synfin.core.portfolio_engine import PortfolioEngine

        # Calm portfolio
        config = multi_asset(n_assets=5, n_steps=1260, n_paths=200, seed=42)
        engine = PortfolioEngine(config)
        portfolio = engine.simulate()

        print(f"  Assets: {config.asset_names}")
        print(f"  Shape : {portfolio.returns_panel.shape}")
        print(f"  Input correlation:\n{config.correlation_matrix}")

        # Sample realized correlation
        eigs = portfolio.eigenvalue_spectrum(path_idx=0)
        print(f"  Eigenvalues: {eigs}")

        # Stressed portfolio
        print("\n--- Stressed portfolio ---")
        stress_config = stressed_portfolio(
            n_assets=5, n_steps=1260, n_paths=200, seed=42,
        )
        stress_engine = PortfolioEngine(stress_config)
        stress_result = stress_engine.simulate()
        print(f"  Shape: {stress_result.returns_panel.shape}")
        stress_eigs = stress_result.eigenvalue_spectrum(path_idx=0)
        print(f"  Stressed eigenvalues: {stress_eigs}")

        return portfolio
    except ImportError as e:
        print(f"  Portfolio engine not available: {e}")
        return None


def main():
    """Run the full demo."""
    print("SynFin — Synthetic Financial Time-Series Simulator")
    print("Full Feature Demonstration\n")

    # 1. Univariate presets
    calm_result = demo_univariate()

    # 2. Custom config
    demo_custom_config()

    # 3. Feature toggling
    demo_feature_toggle()

    # 4. Validation
    report = demo_validation(calm_result)

    # 5. Multivariate
    portfolio = demo_multivariate()

    # 6. Dashboards
    print("\n" + "=" * 60)
    print("GENERATING DASHBOARDS")
    print("=" * 60)

    path = Dashboard.univariate_dashboard(
        calm_result, report=report,
        output_path="synfin_univariate_demo.html",
    )
    print(f"  Univariate dashboard: {path}")

    if portfolio is not None:
        path = Dashboard.portfolio_dashboard(
            portfolio, output_path="synfin_portfolio_demo.html",
        )
        print(f"  Portfolio dashboard : {path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
