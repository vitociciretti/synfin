"""Level 1 – Marginal realism tests.

These tests assess whether individual (univariate) simulated return
series reproduce well-known stylized facts of financial returns:
fat tails, volatility clustering, leverage, Taylor effect,
aggregational Gaussianity, negative skewness, and near-zero raw ACF.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy import stats as sp_stats

from synfin.config import ValidationConfig
from synfin.types import CheckResult, ValidationLevel
from synfin.core.result import UnivariateResult
from synfin._numerics import acf_numba


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class ValidationResult:
    """Outcome of a single validation test."""

    name: str
    level: ValidationLevel
    result: CheckResult
    statistic: float
    threshold: float
    detail: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_LEVEL = ValidationLevel.MARGINAL


def _median_across_paths(per_path_values: np.ndarray) -> float:
    """Return the median of a 1-D array of per-path statistics."""
    return float(np.nanmedian(per_path_values))


def _soft_threshold(
    stat: float, base_thr: float, stderr: float, higher_is_better: bool = True,
) -> CheckResult:
    """Sample-size aware soft threshold.

    Returns PASS if clearly on the right side of the threshold,
    WARN if within ~2 stderr, FAIL otherwise.

    Parameters
    ----------
    stat : float
        Observed statistic.
    base_thr : float
        Crisp threshold.
    stderr : float
        Estimated standard error of *stat*.
    higher_is_better : bool
        If True, stat > base_thr is desired; if False, stat < base_thr.
    """
    if stderr <= 0:
        stderr = 1e-10
    if higher_is_better:
        if stat > base_thr + 2 * stderr:
            return CheckResult.PASS
        if stat > base_thr - 2 * stderr:
            return CheckResult.WARN
        return CheckResult.FAIL
    else:
        if stat < base_thr - 2 * stderr:
            return CheckResult.PASS
        if stat < base_thr + 2 * stderr:
            return CheckResult.WARN
        return CheckResult.FAIL


# ---------------------------------------------------------------------------
# Test 1 – Fat tails (excess kurtosis)
# ---------------------------------------------------------------------------
def test_fat_tails(
    result: UnivariateResult,
    significance: float = 0.05,
) -> ValidationResult:
    """Check that simulated returns exhibit excess kurtosis.

    Financial returns are well-known to have heavier tails than the
    normal distribution. We compute Fisher (excess) kurtosis for every
    path and examine the median.

    PASS  if median excess kurtosis > 3.0
    WARN  if median excess kurtosis > 1.0
    FAIL  otherwise
    """
    kurtosis_per_path = np.array(
        [
            sp_stats.kurtosis(result.returns[:, m], fisher=True)
            for m in range(result.n_paths)
        ]
    )
    median_k = _median_across_paths(kurtosis_per_path)

    if median_k > 3.0:
        outcome = CheckResult.PASS
    elif median_k > 1.0:
        outcome = CheckResult.WARN
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="fat_tails",
        level=_LEVEL,
        result=outcome,
        statistic=median_k,
        threshold=3.0,
        detail=(
            f"Median excess kurtosis = {median_k:.4f} across "
            f"{result.n_paths} paths (PASS > 3.0, WARN > 1.0)."
        ),
    )


# ---------------------------------------------------------------------------
# Test 2 – Volatility clustering (ARCH-LM / Ljung-Box on squared returns)
# ---------------------------------------------------------------------------
def test_vol_clustering(
    result: UnivariateResult,
    significance: float = 0.05,
    max_lag: int = 10,
) -> ValidationResult:
    """Check for volatility clustering via the Ljung-Box test on r^2.

    We compute the autocorrelation of squared returns up to ``max_lag``
    lags using the Numba-jitted ``acf_numba`` and derive the Ljung-Box Q
    statistic:

        Q = n(n+2) * sum_{k=1}^{K} acf[k]^2 / (n - k)

    Under the null of no serial dependence in r^2, Q ~ chi^2(K).
    PASS if the median p-value < significance.
    """
    p_values = np.empty(result.n_paths, dtype=np.float64)

    for m in range(result.n_paths):
        r = result.returns[:, m]
        r2 = r * r
        acf_vals = acf_numba(r2, max_lag)  # shape (max_lag + 1,)
        n = len(r2)

        # Ljung-Box Q statistic
        q_stat = 0.0
        for k in range(1, max_lag + 1):
            q_stat += acf_vals[k] ** 2 / (n - k)
        q_stat *= n * (n + 2)

        p_values[m] = sp_stats.chi2.sf(q_stat, df=max_lag)

    median_p = _median_across_paths(p_values)

    if median_p < significance:
        outcome = CheckResult.PASS
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="vol_clustering",
        level=_LEVEL,
        result=outcome,
        statistic=median_p,
        threshold=significance,
        detail=(
            f"Ljung-Box on r^2 ({max_lag} lags): median p-value = {median_p:.6f} "
            f"(PASS if < {significance})."
        ),
    )


# ---------------------------------------------------------------------------
# Test 3 – Leverage effect
# ---------------------------------------------------------------------------
def test_leverage_effect(
    result: UnivariateResult,
    significance: float = 0.05,
) -> ValidationResult:
    """Check for the leverage (asymmetric volatility) effect.

    The leverage effect implies a negative correlation between current
    returns r_t and future absolute returns |r_{t+1}|.
    PASS if the median correlation is negative.
    """
    corrs = np.empty(result.n_paths, dtype=np.float64)
    for m in range(result.n_paths):
        r = result.returns[:, m]
        corrs[m] = np.corrcoef(r[:-1], np.abs(r[1:]))[0, 1]

    median_corr = _median_across_paths(corrs)

    outcome = CheckResult.PASS if median_corr < 0.0 else CheckResult.FAIL

    return ValidationResult(
        name="leverage_effect",
        level=_LEVEL,
        result=outcome,
        statistic=median_corr,
        threshold=0.0,
        detail=(
            f"Median corr(r_t, |r_{{t+1}}|) = {median_corr:.6f} "
            f"(PASS if < 0)."
        ),
    )


# ---------------------------------------------------------------------------
# Test 4 – Taylor effect
# ---------------------------------------------------------------------------
def test_taylor_effect(
    result: UnivariateResult,
    significance: float = 0.05,
) -> ValidationResult:
    """Check that ACF(|r|^d, lag=1) peaks near d=1.

    The Taylor (1986) effect states that the autocorrelation of |r|^d
    is maximised at d approximately equal to 1. We sweep d in
    [0.25, 3.0] and check that the peak is in the expected range.

    PASS  if peak d in [0.5, 1.5]
    WARN  if peak d in [0.25, 2.0]
    FAIL  otherwise
    """
    d_grid = np.linspace(0.25, 3.0, 20)
    acf_at_d = np.zeros(len(d_grid), dtype=np.float64)

    for i, d in enumerate(d_grid):
        acf_lag1_vals = np.empty(result.n_paths, dtype=np.float64)
        for m in range(result.n_paths):
            r = result.returns[:, m]
            abs_r_d = np.abs(r) ** d
            acf_vals = acf_numba(abs_r_d, 1)
            acf_lag1_vals[m] = acf_vals[1]
        acf_at_d[i] = np.nanmedian(acf_lag1_vals)

    peak_idx = int(np.argmax(acf_at_d))
    peak_d = float(d_grid[peak_idx])

    if 0.5 <= peak_d <= 1.5:
        outcome = CheckResult.PASS
    elif 0.25 <= peak_d <= 2.0:
        outcome = CheckResult.WARN
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="taylor_effect",
        level=_LEVEL,
        result=outcome,
        statistic=peak_d,
        threshold=1.0,
        detail=(
            f"ACF(|r|^d, lag=1) peaks at d = {peak_d:.2f} "
            f"(PASS if in [0.5, 1.5], WARN if in [0.25, 2.0])."
        ),
    )


# ---------------------------------------------------------------------------
# Test 5 – Aggregational Gaussianity
# ---------------------------------------------------------------------------
def test_aggregational_gaussianity(
    result: UnivariateResult,
    significance: float = 0.05,
    horizons: tuple[int, ...] | list[int] = (1, 5, 21, 63),
) -> ValidationResult:
    """Check that kurtosis decreases with aggregation horizon.

    As returns are aggregated over longer horizons, the distribution
    should converge towards Gaussian (CLT). We compute excess kurtosis
    at the given horizons and verify a generally decreasing trend.

    PASS  if kurtosis is monotonically decreasing (with small tolerance)
    WARN  if generally decreasing (at most one violation)
    FAIL  otherwise
    """
    median_kurt = []

    for h in horizons:
        kurt_vals = np.empty(result.n_paths, dtype=np.float64)
        for m in range(result.n_paths):
            r = result.returns[:, m]
            # Non-overlapping aggregation
            n_blocks = len(r) // h
            if n_blocks < 4:
                kurt_vals[m] = np.nan
                continue
            agg = np.array(
                [r[i * h : (i + 1) * h].sum() for i in range(n_blocks)]
            )
            kurt_vals[m] = sp_stats.kurtosis(agg, fisher=True)
        median_kurt.append(_median_across_paths(kurt_vals))

    # Count violations of monotonic decrease
    violations = 0
    for i in range(1, len(median_kurt)):
        if median_kurt[i] > median_kurt[i - 1] + 0.1:  # small tolerance
            violations += 1

    if violations == 0:
        outcome = CheckResult.PASS
    elif violations <= 1:
        outcome = CheckResult.WARN
    else:
        outcome = CheckResult.FAIL

    # Report the kurtosis at the finest resolution as the statistic
    statistic = median_kurt[0] if median_kurt else 0.0

    return ValidationResult(
        name="aggregational_gaussianity",
        level=_LEVEL,
        result=outcome,
        statistic=statistic,
        threshold=0.0,
        detail=(
            f"Kurtosis at horizons {list(horizons)}: "
            f"{[f'{k:.2f}' for k in median_kurt]} — "
            f"{violations} violation(s) of monotonic decrease."
        ),
    )


# ---------------------------------------------------------------------------
# Test 6 – Skewness
# ---------------------------------------------------------------------------
def test_skewness(
    result: UnivariateResult,
    significance: float = 0.05,
) -> ValidationResult:
    """Check that simulated returns are negatively skewed.

    Most equity return series exhibit negative skewness (crash risk).

    PASS  if median skewness < -0.1
    WARN  if median skewness < 0
    FAIL  otherwise
    """
    skew_per_path = np.array(
        [
            sp_stats.skew(result.returns[:, m])
            for m in range(result.n_paths)
        ]
    )
    median_s = _median_across_paths(skew_per_path)

    if median_s < -0.1:
        outcome = CheckResult.PASS
    elif median_s < 0.0:
        outcome = CheckResult.WARN
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="skewness",
        level=_LEVEL,
        result=outcome,
        statistic=median_s,
        threshold=-0.1,
        detail=(
            f"Median skewness = {median_s:.4f} "
            f"(PASS if < -0.1, WARN if < 0)."
        ),
    )


# ---------------------------------------------------------------------------
# Test 7 – ACF decay of raw returns
# ---------------------------------------------------------------------------
def test_acf_decay(
    result: UnivariateResult,
    significance: float = 0.05,
) -> ValidationResult:
    """Check that the ACF of raw returns is near zero at lag 1.

    Efficient-market considerations imply near-zero linear
    autocorrelation in returns.

    PASS  if median |ACF(r, lag=1)| < 0.05
    WARN  if < 0.10
    FAIL  otherwise
    """
    acf1_per_path = np.empty(result.n_paths, dtype=np.float64)
    for m in range(result.n_paths):
        acf_vals = acf_numba(result.returns[:, m], 1)
        acf1_per_path[m] = np.abs(acf_vals[1])

    median_abs_acf1 = _median_across_paths(acf1_per_path)

    if median_abs_acf1 < 0.05:
        outcome = CheckResult.PASS
    elif median_abs_acf1 < 0.10:
        outcome = CheckResult.WARN
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="acf_decay",
        level=_LEVEL,
        result=outcome,
        statistic=median_abs_acf1,
        threshold=0.05,
        detail=(
            f"Median |ACF(r, lag=1)| = {median_abs_acf1:.6f} "
            f"(PASS if < 0.05, WARN if < 0.10)."
        ),
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_level1(
    result: UnivariateResult,
    config: ValidationConfig | float = 0.05,
) -> List[ValidationResult]:
    """Execute all Level-1 marginal realism tests.

    Parameters
    ----------
    result : UnivariateResult
        Simulation output to validate.
    config : ValidationConfig or float
        Full validation config, or significance level for backward compat.

    Returns
    -------
    list[ValidationResult]
        One entry per test.
    """
    if isinstance(config, (int, float)):
        sig = float(config)
        max_lag = 10
        horizons: tuple[int, ...] = (1, 5, 21, 63)
    else:
        sig = config.significance_level
        max_lag = config.acf_max_lag
        horizons = config.aggregation_horizons

    return [
        test_fat_tails(result, sig),
        test_vol_clustering(result, sig, max_lag=max_lag),
        test_leverage_effect(result, sig),
        test_taylor_effect(result, sig),
        test_aggregational_gaussianity(result, sig, horizons=horizons),
        test_skewness(result, sig),
        test_acf_decay(result, sig),
    ]
