---
title: 'SynFin: A Modular Monte Carlo Simulator for Synthetic Financial Time Series'
tags:
  - Python
  - finance
  - Monte Carlo simulation
  - GARCH
  - regime switching
  - copula
  - synthetic data
authors:
  - name: Vito Ciciretti
    orcid: 0000-0000-0000-0000
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 7 March 2026
bibliography: paper.bib
---

# Summary

SynFin is a Python library for generating realistic synthetic financial time series with fine-grained control over the data-generating process.
It combines GJR-GARCH volatility dynamics [@glosten1993], Hansen's skewed Student-$t$ innovations [@hansen1994], Merton jump diffusion [@merton1976], Markov regime switching [@hamilton1989], and multivariate dependence via Gaussian, Student-$t$, and Clayton copulas [@sklar1959] into a single modular framework.
All computationally intensive kernels are accelerated with Numba [@lam2016numba], and a built-in validation pipeline checks that simulated data reproduces the stylized facts of empirical asset returns [@cont2001].

# Statement of Need

Quantitative finance research frequently requires controlled experiments where the ground truth is known — for example, testing whether a regime detection model can recover known regime labels, or whether a risk model correctly estimates tail probabilities under fat-tailed dynamics.
Real market data cannot serve this purpose because the true data-generating process is unobservable.

Existing simulation tools address parts of this problem in isolation.
The `arch` package [@sheppard2024arch] provides GARCH estimation and simulation but lacks multivariate copula dependence, regime switching, and jump processes.
The `statsmodels` Markov-switching module implements regime estimation but not simulation with GARCH dynamics within each regime.
General-purpose libraries like `numpy` and `scipy` can generate random variates but require substantial effort to compose into a realistic financial return process that exhibits the joint presence of fat tails, volatility clustering, leverage effects, and tail dependence.

SynFin fills this gap by offering a unified simulator that:

- Generates univariate and multivariate return series with all major stylized facts present simultaneously.
- Exposes every parameter through frozen dataclass configurations, enabling controlled ablation studies where individual features (fat tails, GARCH, jumps, regimes) are toggled on or off.
- Provides ground-truth regime labels and transition weights, which are essential for validating detection and forecasting models without data leakage.
- Supports gradual regime transitions (linear blending over configurable windows), which are more realistic than instant Markov switches and create a fundamentally different detection problem.
- Includes a calibration module that fits all model parameters from historical returns via multi-start GARCH QML, Hamilton filtering, and innovation MLE, enabling round-trip experiments (simulate $\to$ calibrate $\to$ re-simulate).
- Ships with a five-level validation pipeline that checks marginal properties (fat tails, volatility clustering), joint properties (eigenvalue spectrum, tail dependence), and dynamic properties (drawdown realism, vol-of-vol) against configurable thresholds.

# Architecture

SynFin follows a layered architecture.
The configuration layer consists of frozen Python dataclasses (`UnivariateConfig`, `PortfolioConfig`) that fully specify the data-generating process.
The component layer implements individual building blocks: innovations, volatility models, mean models, jump processes, and regime dynamics.
The engine layer (`UnivariateEngine`, `PortfolioEngine`) orchestrates components into a simulation pipeline.
The calibration layer inverts the pipeline, fitting configurations from observed data.

For multivariate simulation, SynFin generates correlated innovations using a copula model, then passes them through per-asset univariate engines.
Regime-dependent factor loadings allow the correlation structure to shift across regimes, producing time-varying cross-asset dependence without manual intervention.

Computationally intensive inner loops — the GJR-GARCH recursion, copula sampling, regime-state simulation, and transition-weight blending — are implemented as Numba-JIT-compiled functions, achieving performance comparable to compiled languages while maintaining pure-Python readability.

# Key Features

| Feature | Implementation |
|---|---|
| Volatility | GJR-GARCH(1,1) with leverage effect and stationarity checks |
| Innovations | Gaussian, Hansen skewed Student-$t$ (fat tails + asymmetry) |
| Jumps | Merton jump diffusion (Poisson-Gaussian) |
| Regimes | Markov switching with per-regime dynamics, gradual transitions |
| Copulas | Gaussian, Student-$t$ (tail dependence), Clayton (lower-tail dependence) |
| Correlation | Eigenvalue-based shocks (Marchenko-Pastur detection), Higham nearest-PSD projection |
| Factor model | Linear factor model with regime-dependent loadings |
| Calibration | Multi-start GARCH QML, Hamilton filter, innovation MLE, Hessian-based CIs |
| Validation | Five-level pipeline: marginal, joint, dynamics, coverage, discriminative |

# Example Usage

```python
from synfin import UnivariateEngine
from synfin.presets import equity_calm

config = equity_calm(n_steps=2520, n_paths=500, seed=42)
result = UnivariateEngine(config).simulate()

print(f"Median Sharpe: {result.sharpe_ratio().mean():.3f}")
print(f"Median max DD: {result.max_drawdown().mean():.3%}")
```

Six ready-made presets are provided (`gaussian_baseline`, `equity_calm`, `equity_crisis`, `regime_switching`, `multi_asset`, `stressed_portfolio`), and every parameter can be overridden for custom experiments.

# Research Applications

SynFin has been used in several research projects by the author, including studies of graph-theoretic features for financial regime detection, where controlled experiments with known regime labels revealed that previously reported detection accuracies were artifacts of test-set leakage.
The gradual transition feature was specifically developed to study how transition dynamics affect the detectability of regime changes, a question that cannot be addressed with real data alone.

# Acknowledgements

The author thanks the developers of NumPy, SciPy, Numba, and Plotly, on which SynFin is built.

# References
