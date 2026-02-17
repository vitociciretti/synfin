"""Level 3 -- Dynamic realism tests.

These tests assess the temporal dynamics of the simulated series:
drawdown realism, volatility-of-volatility, regime persistence,
and multifractal scaling properties.
"""

from __future__ import annotations

from typing import List

import numpy as np

from synfin.config import ValidationConfig
from synfin.types import CheckResult, ValidationLevel
from synfin.core.result import UnivariateResult
from synfin.validation.level1_marginal import ValidationResult

_LEVEL = ValidationLevel.DYNAMICS


# ---------------------------------------------------------------------------
# Test 1 -- Drawdown realism
# ---------------------------------------------------------------------------
def test_drawdown_realism(
    result: UnivariateResult,
    significance: float = 0.05,
    drawdown_range: tuple[float, float] | None = None,
) -> ValidationResult:
    """Check that maximum drawdowns are in a realistic range.

    The expected drawdown range scales with ``sqrt(n_steps / 252)``, so
    longer simulations have wider acceptable bounds. If ``drawdown_range``
    is None (default), bounds are computed automatically.

    PASS  if dd_lo <= median max DD <= dd_hi
    FAIL  otherwise
    """
    max_dd = result.max_drawdown()  # (n_paths,)
    median_dd = float(np.median(max_dd))

    if drawdown_range is None:
        # Scale bounds with sqrt(years): base calibrated for 1yr (252 steps)
        years = result.n_steps / 252.0
        scale = np.sqrt(max(years, 0.25))
        dd_lo = -0.35 * scale   # floor scales with sqrt(T)
        dd_hi = -0.02 * scale   # ceiling scales with sqrt(T)
        dd_lo = max(dd_lo, -0.90)  # absolute floor
    else:
        dd_lo, dd_hi = drawdown_range

    if dd_lo <= median_dd <= dd_hi:
        outcome = CheckResult.PASS
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="drawdown_realism",
        level=_LEVEL,
        result=outcome,
        statistic=median_dd,
        threshold=dd_hi,
        detail=(
            f"Median max drawdown = {median_dd:.4f} "
            f"(PASS if in [{dd_lo}, {dd_hi}])."
        ),
    )


# ---------------------------------------------------------------------------
# Test 2 -- Volatility of volatility
# ---------------------------------------------------------------------------
def test_vol_of_vol(
    result: UnivariateResult,
    significance: float = 0.05,
    window: int = 21,
) -> ValidationResult:
    """Check that realised volatility itself varies over time.

    We compute rolling realised vol with the given ``window`` and then
    take the standard deviation of that series across time.  If
    volatility is constant (no clustering) this will be very small.

    PASS  if median vol-of-vol > 0.01
    FAIL  otherwise
    """
    rvol = result.realized_vol(window=window)  # (T, M), NaN-padded
    vov_per_path = np.nanstd(rvol, axis=0)  # (M,)
    median_vov = float(np.nanmedian(vov_per_path))

    outcome = CheckResult.PASS if median_vov > 0.01 else CheckResult.FAIL

    return ValidationResult(
        name="vol_of_vol",
        level=_LEVEL,
        result=outcome,
        statistic=median_vov,
        threshold=0.01,
        detail=(
            f"Median vol-of-vol = {median_vov:.6f} "
            f"(PASS if > 0.01, window={window})."
        ),
    )


# ---------------------------------------------------------------------------
# Test 3 -- Regime persistence
# ---------------------------------------------------------------------------
def test_regime_persistence(
    result: UnivariateResult,
    significance: float = 0.05,
) -> ValidationResult:
    """Check that regime states (if present) are persistent.

    A realistic Markov-switching model should produce regime durations
    averaging at least 10 periods.

    PASS  if mean run length >= 10
    WARN  if mean run length >= 5
    SKIP  if no regime states
    FAIL  otherwise
    """
    if result.regime_states is None:
        return ValidationResult(
            name="regime_persistence",
            level=_LEVEL,
            result=CheckResult.SKIP,
            statistic=0.0,
            threshold=10.0,
            detail="No regime states present; test skipped.",
        )

    run_lengths: list[int] = []
    for m in range(result.n_paths):
        states = result.regime_states[:, m]
        current_len = 1
        for t in range(1, len(states)):
            if states[t] == states[t - 1]:
                current_len += 1
            else:
                run_lengths.append(current_len)
                current_len = 1
        run_lengths.append(current_len)

    mean_rl = float(np.mean(run_lengths))

    if mean_rl >= 10.0:
        outcome = CheckResult.PASS
    elif mean_rl >= 5.0:
        outcome = CheckResult.WARN
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="regime_persistence",
        level=_LEVEL,
        result=outcome,
        statistic=mean_rl,
        threshold=10.0,
        detail=(
            f"Mean regime run length = {mean_rl:.1f} "
            f"(PASS if >= 10, WARN if >= 5)."
        ),
    )


# ---------------------------------------------------------------------------
# Test 4 -- Multifractal scaling
# ---------------------------------------------------------------------------
def test_multifractal_scaling(
    result: UnivariateResult,
    significance: float = 0.05,
) -> ValidationResult:
    """Check that the scaling exponent tau(q) is concave in q.

    Financial returns are multifractal: the empirical structure function
    S(q, delta) ~ delta^{tau(q)} has a concave tau(q), unlike a simple
    Brownian motion where tau(q) = q/2 (linear).

    We estimate tau(q) for q in [0.5, 1, 2, 3, 4] by log-log regression
    of S(q, delta) against delta for delta in [1, 2, 5, 10, 21].

    PASS  if the second finite-difference of tau(q) is negative (concave)
    WARN  if only mildly non-concave
    FAIL  otherwise
    """
    q_values = np.array([0.5, 1.0, 2.0, 3.0, 4.0])
    deltas = np.array([1, 2, 5, 10, 21])

    # Aggregate across multiple paths for robustness
    M = result.n_paths
    n_sample_paths = min(M, 10)
    mean_sd_values = []

    for p_idx in range(n_sample_paths):
        r = result.returns[:, p_idx]
        T = len(r)

        tau_est = np.empty(len(q_values))
        for qi, q in enumerate(q_values):
            log_s = []
            log_d = []
            for delta in deltas:
                n_blocks = T // delta
                if n_blocks < 2:
                    continue
                agg = np.array([
                    np.abs(r[i * delta:(i + 1) * delta].sum()) for i in range(n_blocks)
                ])
                s_q = np.mean(agg ** q)
                if s_q > 0:
                    log_s.append(np.log(s_q))
                    log_d.append(np.log(delta))

            if len(log_s) >= 2:
                coeffs = np.polyfit(log_d, log_s, 1)
                tau_est[qi] = coeffs[0]
            else:
                tau_est[qi] = q / 2.0  # fallback: Brownian

        second_diffs = np.diff(tau_est, n=2)
        mean_sd_values.append(float(np.mean(second_diffs)))

    mean_sd = float(np.median(mean_sd_values))

    if mean_sd < -0.01:
        outcome = CheckResult.PASS
    elif mean_sd < 0.01:
        outcome = CheckResult.WARN
    else:
        outcome = CheckResult.FAIL

    return ValidationResult(
        name="multifractal_scaling",
        level=_LEVEL,
        result=outcome,
        statistic=mean_sd,
        threshold=-0.01,
        detail=(
            f"Mean second-diff of tau(q) = {mean_sd:.6f} "
            f"(PASS if < -0.01, concave)."
        ),
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_level3(
    result: UnivariateResult,
    config: ValidationConfig | float = 0.05,
) -> List[ValidationResult]:
    """Execute all Level-3 dynamic realism tests.

    Parameters
    ----------
    result : UnivariateResult
        Simulation output to validate.
    config : ValidationConfig or float
        Full validation config, or significance level for backward compat.
    """
    if isinstance(config, (int, float)):
        sig = float(config)
        dd_range = None  # auto-scale with n_steps
        vov_window = 21
    else:
        sig = config.significance_level
        dd_range = config.drawdown_range
        vov_window = config.vol_of_vol_window

    return [
        test_drawdown_realism(result, sig, drawdown_range=dd_range),
        test_vol_of_vol(result, sig, window=vov_window),
        test_regime_persistence(result, sig),
        test_multifractal_scaling(result, sig),
    ]
