"""Calibration module: fit synfin model parameters from historical returns.

Pipeline order: mean -> GARCH -> innovation -> jumps
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from synfin.config import (
    InnovationConfig,
    JumpConfig,
    MeanConfig,
    PortfolioConfig,
    RegimeConfig,
    UnivariateConfig,
    VolatilityConfig,
)
from synfin.calibration.mean import calibrate_mean
from synfin.calibration.garch import calibrate_garch, GARCHFitResult
from synfin.calibration.innovation import calibrate_innovation
from synfin.calibration.jumps import calibrate_jumps
from synfin.calibration.portfolio import (
    calibrate_portfolio,
    estimate_correlation,
    estimate_copula_dof,
)
from synfin.calibration.regime import calibrate_regime, RegimeFitResult


@dataclass
class CalibrationResult:
    """Container for univariate calibration outputs."""

    config: UnivariateConfig
    standardized_residuals: np.ndarray
    conditional_volatility: np.ndarray
    log_likelihood: float
    aic: float
    bic: float
    diagnostics: dict = field(default_factory=dict)


class Calibrator:
    """Unified calibration interface.

    Fits synfin model parameters from a historical return series
    and returns the same frozen Config objects the engines consume.

    Parameters
    ----------
    returns : ndarray, shape (T,)
        Daily log-return series.
    dt : float
        Time step in years (default: 1/252 for daily).
    """

    def __init__(self, returns: np.ndarray, dt: float = 1 / 252) -> None:
        self._returns = np.asarray(returns, dtype=np.float64).ravel()
        self._dt = dt

    def fit_univariate(
        self,
        max_ar_order: int = 5,
        jump_threshold: float = 3.0,
    ) -> CalibrationResult:
        """Full calibration pipeline: mean -> GARCH -> innovations -> jumps.

        Parameters
        ----------
        max_ar_order : int
            Maximum AR order for mean model selection.
        jump_threshold : float
            Standard-deviation threshold for jump detection.

        Returns
        -------
        CalibrationResult
        """
        returns = self._returns
        T = len(returns)

        # 1. Fit AR(p) mean model
        mean_cfg = calibrate_mean(returns, max_p=max_ar_order)

        # Compute mean residuals
        if mean_cfg.enabled and mean_cfg.p > 0:
            p = mean_cfg.p
            resid = returns.copy()
            for t in range(p, T):
                mu = mean_cfg.c
                for k, phi_k in enumerate(mean_cfg.phi):
                    mu += phi_k * returns[t - 1 - k]
                resid[t] = returns[t] - mu
        else:
            resid = returns - mean_cfg.c

        # 2. Fit GJR-GARCH on mean residuals
        garch_result: GARCHFitResult = calibrate_garch(resid)
        vol_cfg = garch_result.config
        z = garch_result.standardized_residuals
        sigma = np.sqrt(garch_result.conditional_variance)

        # 3. Fit innovation distribution on standardized residuals
        innov_cfg = calibrate_innovation(z)

        # 4. Detect and fit jumps from standardized residuals
        jump_cfg = calibrate_jumps(z, sigma, threshold=jump_threshold)

        # Assemble config
        config = UnivariateConfig(
            innovation=innov_cfg,
            volatility=vol_cfg,
            mean=mean_cfg,
            regime=RegimeConfig(enabled=False),
            jump=jump_cfg,
            n_steps=T,
            n_paths=1000,
            dt=self._dt,
        )

        return CalibrationResult(
            config=config,
            standardized_residuals=z,
            conditional_volatility=sigma,
            log_likelihood=garch_result.log_likelihood,
            aic=garch_result.aic,
            bic=garch_result.bic,
            diagnostics={
                "mean_order": mean_cfg.p,
                "garch_persistence": vol_cfg.alpha + vol_cfg.beta + vol_cfg.gamma / 2,
                "garch_param_std_errors": garch_result.param_std_errors,
                "garch_converged": garch_result.converged,
                "innovation_type": innov_cfg.distribution.name,
                "n_jumps_detected": int(np.sum(np.abs(z) > jump_threshold)),
                "jump_enabled": jump_cfg.enabled,
            },
        )

    @staticmethod
    def fit_portfolio(
        returns_panel: np.ndarray,
        asset_configs: tuple[UnivariateConfig, ...] | None = None,
        dt: float = 1 / 252,
    ) -> PortfolioConfig:
        """Calibrate N-asset portfolio from a returns panel.

        Parameters
        ----------
        returns_panel : ndarray, shape (T, N)
            Panel of asset returns.
        asset_configs : tuple of UnivariateConfig, optional
            Pre-fitted configs for each asset. If None, each column
            is calibrated independently.
        dt : float
            Time step in years.

        Returns
        -------
        PortfolioConfig
        """
        returns_panel = np.asarray(returns_panel, dtype=np.float64)
        T, N = returns_panel.shape

        # Fit per-asset configs if not provided
        if asset_configs is None:
            configs = []
            for j in range(N):
                cal = Calibrator(returns_panel[:, j], dt=dt)
                result = cal.fit_univariate()
                configs.append(result.config)
            asset_configs = tuple(configs)

        # Estimate correlation and copula
        R, copula_cfg = calibrate_portfolio(returns_panel)

        asset_names = tuple(f"Asset_{j}" for j in range(N))

        return PortfolioConfig(
            asset_names=asset_names,
            asset_configs=asset_configs,
            correlation_matrix=R,
            copula=copula_cfg,
            n_steps=T,
            n_paths=1000,
            dt=dt,
        )


__all__ = [
    "Calibrator",
    "CalibrationResult",
    "GARCHFitResult",
    "RegimeFitResult",
    "calibrate_mean",
    "calibrate_garch",
    "calibrate_innovation",
    "calibrate_jumps",
    "calibrate_regime",
    "calibrate_portfolio",
    "estimate_correlation",
    "estimate_copula_dof",
    "InnovationConfig",
    "JumpConfig",
    "MeanConfig",
    "VolatilityConfig",
]
