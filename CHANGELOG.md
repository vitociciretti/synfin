# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-03-07

### Added
- GJR-GARCH(1,1) volatility with leverage effect and stationarity checks
- Hansen skewed Student-t innovations (fat tails + asymmetry)
- Merton jump diffusion (Poisson-Gaussian)
- Markov regime switching with per-regime dynamics and gradual transitions
- AR(p) conditional mean
- Multi-asset simulation via Student-t / Clayton copulas or linear factor model
- Regime-dependent factor loadings for time-varying correlations
- Eigenvalue-based correlation shocks (Marchenko-Pastur signal detection)
- Automatic correlation matrix sanitization (Higham nearest-PSD projection)
- 5-level validation pipeline with configurable thresholds
- Calibration module: multi-start GARCH QML, Hamilton filter regime detection, Hessian-based confidence intervals
- Numba-accelerated kernels for GARCH, copula, regime simulation, and calibration
- Interactive Plotly dashboards
- 6 ready-made presets (gaussian_baseline, equity_calm, equity_crisis, regime_switching, multi_asset, stressed_portfolio)
- LaTeX technical documentation with full mathematical specification
