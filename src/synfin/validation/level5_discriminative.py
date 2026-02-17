"""Level 5 -- Discriminative power tests.

These tests check that the simulated data cannot be trivially exploited
by simple trading strategies, ensuring it does not contain artefacts
that would bias backtesting.
"""

from __future__ import annotations

from typing import List

import numpy as np

from synfin.config import ValidationConfig
from synfin.types import CheckResult, ValidationLevel
from synfin.core.result import UnivariateResult
from synfin.validation.level1_marginal import ValidationResult

_LEVEL = ValidationLevel.DISCRIMINATIVE


# ---------------------------------------------------------------------------
# Test 1 -- Known strategy (momentum)
# ---------------------------------------------------------------------------
def test_known_strategy(
    result: UnivariateResult,
    significance: float = 0.05,
    lookback: int = 21,
) -> ValidationResult:
    """Check that a simple momentum strategy does not produce unrealistic alpha.

    We apply a ``lookback``-day momentum signal: long if past cumulative
    return > 0, short otherwise.  The resulting Sharpe ratio should be
    < 1.0 -- if higher, the simulated data likely contains exploitable
    autocorrelation artefacts.

    PASS  if median strategy Sharpe < 1.0
    WARN  if < 1.5
    FAIL  otherwise
    """
    T = result.n_steps
    if T <= lookback + 1:
        return ValidationResult(
            name="known_strategy",
            level=_LEVEL,
            result=CheckResult.SKIP,
            statistic=0.0,
            threshold=1.0,
            detail="Series too short for momentum test.",
        )

    sharpes = np.empty(result.n_paths, dtype=np.float64)
    for m in range(result.n_paths):
        r = result.returns[:, m]
        # Signal: sign of past cumulative return
        signal = np.zeros(T, dtype=np.float64)
        for t in range(lookback, T):
            signal[t] = 1.0 if r[t - lookback:t].sum() > 0 else -1.0

        strat_returns = signal * r
        active = strat_returns[lookback:]
        std = np.std(active, ddof=1)
        if std < 1e-15:
            sharpes[m] = 0.0
        else:
            sharpes[m] = np.mean(active) / std * np.sqrt(252)

    median_sharpe = float(np.median(sharpes))

    if abs(median_sharpe) < 1.0:
        outcome = CheckResult.PASS
    elif abs(median_sharpe) < 1.5:
        outcome = CheckResult.WARN
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="known_strategy",
        level=_LEVEL,
        result=outcome,
        statistic=median_sharpe,
        threshold=1.0,
        detail=(
            f"Median momentum Sharpe = {median_sharpe:.4f} "
            f"(PASS if |Sharpe| < 1.0, lookback={lookback})."
        ),
    )


# ---------------------------------------------------------------------------
# Test 2 -- Overfit detection (IS vs OOS)
# ---------------------------------------------------------------------------
def test_overfit_detection(
    result: UnivariateResult,
    significance: float = 0.05,
    ma_fast: int = 5,
    ma_slow: int = 21,
) -> ValidationResult:
    """Check that in-sample strategy performance degrades out-of-sample.

    Split paths into in-sample (first half) and out-of-sample (second
    half).  Fit a simple moving-average crossover on IS, then apply OOS.
    PASS if OOS Sharpe is lower than IS Sharpe (expected).

    The crossover strategy goes long when the ``ma_fast``-day MA exceeds
    the ``ma_slow``-day MA, and short otherwise.
    """
    T = result.n_steps
    half = T // 2
    if half < ma_slow + 5:
        return ValidationResult(
            name="overfit_detection",
            level=_LEVEL,
            result=CheckResult.SKIP,
            statistic=0.0,
            threshold=0.0,
            detail="Series too short for IS/OOS split.",
        )

    def _ma_crossover_sharpe(r: np.ndarray) -> float:
        """Sharpe of MA crossover strategy on return series *r*."""
        n = len(r)
        if n < ma_slow:
            return 0.0
        prices = np.exp(np.cumsum(r))
        ma_f = np.convolve(prices, np.ones(ma_fast) / ma_fast, mode="full")[:n]
        ma_s = np.convolve(prices, np.ones(ma_slow) / ma_slow, mode="full")[:n]
        signal = np.where(ma_f > ma_s, 1.0, -1.0)
        signal[:ma_slow] = 0.0
        strat = signal * r
        active = strat[ma_slow:]
        std = np.std(active, ddof=1)
        if std < 1e-15:
            return 0.0
        return float(np.mean(active) / std * np.sqrt(252))

    is_sharpes = np.empty(result.n_paths)
    oos_sharpes = np.empty(result.n_paths)
    for m in range(result.n_paths):
        r = result.returns[:, m]
        is_sharpes[m] = _ma_crossover_sharpe(r[:half])
        oos_sharpes[m] = _ma_crossover_sharpe(r[half:])

    median_is = float(np.median(is_sharpes))
    median_oos = float(np.median(oos_sharpes))
    degradation = abs(median_is) - abs(median_oos)

    # OOS should be worse (degradation >= 0) or both near zero
    if degradation >= -0.1 or (abs(median_is) < 0.3 and abs(median_oos) < 0.3):
        outcome = CheckResult.PASS
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="overfit_detection",
        level=_LEVEL,
        result=outcome,
        statistic=degradation,
        threshold=0.0,
        detail=(
            f"IS Sharpe={median_is:.3f}, OOS Sharpe={median_oos:.3f}, "
            f"degradation={degradation:.3f} "
            f"(PASS if OOS <= IS or both near zero, "
            f"MA={ma_fast}/{ma_slow})."
        ),
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_level5(
    result: UnivariateResult,
    config: ValidationConfig | float = 0.05,
) -> List[ValidationResult]:
    """Execute all Level-5 discriminative power tests.

    Parameters
    ----------
    result : UnivariateResult
        Simulation output to validate.
    config : ValidationConfig or float
        Full validation config, or significance level for backward compat.
    """
    if isinstance(config, (int, float)):
        sig = float(config)
        mom_lb = 21
        maf, mas = 5, 21
    else:
        sig = config.significance_level
        mom_lb = config.momentum_lookback
        maf = config.ma_fast
        mas = config.ma_slow

    return [
        test_known_strategy(result, sig, lookback=mom_lb),
        test_overfit_detection(result, sig, ma_fast=maf, ma_slow=mas),
    ]
