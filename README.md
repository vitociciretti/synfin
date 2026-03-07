# SynFin

[![Tests](https://github.com/vitociciretti/synfin/actions/workflows/tests.yml/badge.svg)](https://github.com/vitociciretti/synfin/actions/workflows/tests.yml)
[![PyPI version](https://img.shields.io/pypi/v/synfin.svg)](https://pypi.org/project/synfin/)
[![Python](https://img.shields.io/pypi/pyversions/synfin.svg)](https://pypi.org/project/synfin/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A modular Monte Carlo simulator for generating realistic synthetic financial time series with fine-grained control over stylized facts.

## Features

- **GJR-GARCH(1,1) volatility** with leverage effect and runtime stationarity checks
- **Hansen skewed Student-t innovations** (fat tails + asymmetry)
- **Merton jump diffusion** (Poisson-Gaussian)
- **Markov regime switching** with per-regime dynamics
- **AR(p) conditional mean**
- **Multi-asset simulation** via Student-t / Clayton copulas or a linear factor model
- **Eigenvalue-based correlation shocks** (Marchenko-Pastur signal detection)
- **Automatic correlation matrix sanitization** (Higham nearest-PSD projection)
- **5-level validation pipeline** with configurable thresholds
- **Calibration module** — fit model parameters from historical data (multi-start GARCH QML, Hamilton filter regime detection, Hessian-based confidence intervals)
- **Numba-accelerated kernels** for GARCH, copula, regime simulation, and calibration
- **Interactive Plotly dashboards**

## Installation

```bash
pip install .
```

For development (includes pytest and plotly):

```bash
pip install .[dev]
```

Requires Python 3.10+.

## Quick start

```python
from synfin import UnivariateConfig, UnivariateEngine
from synfin.presets import equity_calm

# Pick a preset and simulate
config = equity_calm(n_steps=2520, n_paths=500, seed=42)
engine = UnivariateEngine(config)
result = engine.simulate()

print(f"Median Sharpe:       {result.sharpe_ratio().mean():.3f}")
print(f"Median max drawdown: {result.max_drawdown().mean():.3%}")

# Validate against stylized facts
from synfin.validation.report import ValidationPipeline
from synfin.presets import default_validation

pipeline = ValidationPipeline(default_validation())
report = pipeline.validate_univariate(result)

# Interactive dashboard (opens browser)
from synfin.visualization.dashboard import Dashboard
Dashboard.univariate_dashboard(result, report=report)
```

## Calibration from data

```python
from synfin import Calibrator

# Fit all parameters from historical returns
calibrator = Calibrator(returns)
result = calibrator.fit_univariate()

# Hessian-based 95% confidence intervals
for param, se in result.diagnostics["garch_param_std_errors"].items():
    fitted = getattr(result.config.volatility, param)
    print(f"{param}: {fitted:.5f} +/- {1.96*se:.5f}")

# Regime detection via Hamilton filter
from synfin.calibration import calibrate_regime
regime_fit = calibrate_regime(returns, n_regimes=2)
print(regime_fit.regime_volatilities)  # [calm_vol, stressed_vol]

# Round-trip: simulate with calibrated config
engine = UnivariateEngine(result.config)
sim = engine.simulate(seed=42)
```

## Multi-asset example

```python
from synfin.presets import multi_asset
from synfin import PortfolioEngine

config = multi_asset(n_steps=2520, n_paths=200, seed=42)
engine = PortfolioEngine(config)
result = engine.simulate()

print(f"Assets: {result.asset_names}")
print(f"Panel shape: {result.returns_panel.shape}")  # (N, T, M)
```

## Presets

| Preset | Description |
|---|---|
| `gaussian_baseline` | Pure Gaussian returns (null model) |
| `equity_calm` | Realistic equity with GARCH + skewed-t + jumps |
| `equity_crisis` | Stressed scenario (high vol, frequent jumps) |
| `regime_switching` | Two-regime Markov dynamics |
| `multi_asset` | Correlated portfolio with Student-t copula |
| `stressed_portfolio` | Correlation breakdown scenario |

## Project structure

```
src/synfin/
  config.py              # Frozen dataclass configs
  presets.py             # Ready-made configurations
  types.py               # Enums (VolatilityType, CopulaType, ...)
  components/            # Innovation, volatility, jump, mean, regime
  core/                  # UnivariateEngine, PortfolioEngine, Result
  calibration/           # GARCH QML, innovation MLE, Hamilton filter
  multivariate/          # Copula, correlation, factor model, shocks
  validation/            # 5-level validation pipeline
  visualization/         # Plotly dashboards
  _numerics/             # Numba-accelerated kernels
tests/                   # pytest suite
examples/                # quickstart.py, full_demo.py, synfin_playground.ipynb
docs/                    # LaTeX technical documentation + PDF
```

## Tests

```bash
python -m pytest tests/ -v
```

## Documentation

See [docs/technical_doc.pdf](docs/technical_doc.pdf) for the full mathematical specification.

## License

MIT
