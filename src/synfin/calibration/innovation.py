"""Hansen skewed-t innovation calibration via MLE with multi-start."""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import minimize

from synfin.config import InnovationConfig
from synfin.components.innovations import SkewedTInnovation
from synfin.types import InnovationType


def _skewt_neg_ll(params: np.ndarray, z: np.ndarray) -> float:
    """Negative log-likelihood for Hansen skewed-t."""
    nu, lam = params
    try:
        cfg = InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
            nu=nu,
            lam=lam,
        )
        innov = SkewedTInnovation(cfg)
        ll = float(np.sum(innov.log_pdf(z)))
        if not np.isfinite(ll):
            return 1e10
        return -ll
    except (ValueError, ZeroDivisionError):
        return 1e10


def _make_innovation_starts(z: np.ndarray) -> list[np.ndarray]:
    """Generate starting points informed by sample moments.

    Returns 4 starting points covering different tail/skew regimes.
    """
    sample_kurt = float(stats.kurtosis(z, fisher=True))
    sample_skew = float(stats.skew(z))

    # Heuristic: map excess kurtosis to approximate nu
    # For t(nu), excess kurtosis = 6/(nu-4) when nu>4
    if sample_kurt > 0.5:
        nu_hint = max(2.5, 6.0 / sample_kurt + 4.0)
    else:
        nu_hint = 30.0
    nu_hint = min(nu_hint, 40.0)

    # Heuristic: skewness -> lam hint
    lam_hint = np.clip(-0.5 * sample_skew, -0.8, 0.8)

    return [
        np.array([nu_hint, lam_hint]),          # moment-guided
        np.array([5.0, 0.0]),                   # moderate symmetric
        np.array([3.5, -0.2]),                  # heavy tails + neg skew
        np.array([15.0, lam_hint * 0.5]),       # light tails + mild skew
    ]


def calibrate_innovation(
    standardized_residuals: np.ndarray,
) -> InnovationConfig:
    """Fit Hansen skewed-t distribution to standardized residuals.

    Uses multi-start optimization with 4 starting points (including
    one guided by sample moments) and compares the best skewed-t fit
    against Gaussian via AIC.

    Parameters
    ----------
    standardized_residuals : ndarray, shape (T,)
        GARCH-filtered standardized residuals.

    Returns
    -------
    InnovationConfig
    """
    z = np.asarray(standardized_residuals, dtype=np.float64).ravel()
    T = len(z)

    # Gaussian baseline log-likelihood
    ll_gauss = float(np.sum(stats.norm.logpdf(z)))
    aic_gauss = -2 * ll_gauss + 2 * 0  # 0 free params (standardized)

    # Multi-start skewed-t MLE
    bounds = [(2.1, 50.0), (-0.99, 0.99)]
    starting_points = _make_innovation_starts(z)

    best_nll = np.inf
    best_params = np.array([5.0, 0.0])

    for x0 in starting_points:
        x0_clipped = np.clip(
            x0,
            [b[0] for b in bounds],
            [b[1] for b in bounds],
        )
        try:
            result = minimize(
                _skewt_neg_ll, x0_clipped, args=(z,),
                method="L-BFGS-B", bounds=bounds,
            )
        except (ValueError, np.linalg.LinAlgError):
            continue

        if result.fun < best_nll:
            best_nll = result.fun
            best_params = result.x

    nu_hat, lam_hat = best_params
    ll_skewt = -best_nll
    aic_skewt = -2 * ll_skewt + 2 * 2  # 2 free params

    # Prefer skewed-t only if it improves AIC
    if aic_skewt < aic_gauss:
        return InnovationConfig(
            enabled=True,
            distribution=InnovationType.SKEWED_T,
            nu=float(nu_hat),
            lam=float(lam_hat),
        )

    return InnovationConfig(
        enabled=True,
        distribution=InnovationType.GAUSSIAN,
    )
